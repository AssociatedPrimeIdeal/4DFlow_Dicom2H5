import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

from dicom2h5.converter import check_file_core, derive_spatial_metadata, get_flow_data, get_resolution_from_ds


class NmsFlowPhantom(unittest.TestCase):
    def test_private_frame_order_signed_scaling_and_set_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = []
            for channel, label in enumerate((None, "LR", None, "FH"), 1):
                for z in (2, 1):
                    for t in (2, 1):
                        ds = Dataset()
                        ds.file_meta = FileMetaDataset()
                        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
                        ds.SOPClassUID, ds.SOPInstanceUID = MRImageStorage, generate_uid()
                        ds.Manufacturer, ds.FrameOfReferenceUID, ds.AcquisitionNumber = "NMS", "1.2.3", 4
                        ds.PixelSpacing, ds.SliceThickness = [1.2, 1.3], 3
                        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, -1]
                        ds.ImagePositionPatient = [2 * z, 0, 0]
                        ds.TriggerTime, ds.TemporalPositionIdentifier, ds.HeartRate = 0, 1, 60
                        ds.Rows, ds.Columns, ds.SamplesPerPixel = 2, 3, 1
                        ds.PhotometricInterpretation = "MONOCHROME2"
                        ds.BitsStored = ds.BitsAllocated = 16
                        ds.HighBit, ds.PixelRepresentation = 15, int(channel != 1)
                        ds.add_new((0x5601, 0x1060), "UT", "PCA_MAG" if channel == 1 else "PCA_PHASE_DIFF")
                        for tag, value in ((0x1108, 2), (0x1110, z), (0x1116, 2), (0x1118, t),
                                           (0x1120, 4), (0x1122, channel)):
                            ds.add_new((0x5601, tag), "IS", value)
                        if label:
                            ds.add_new((0x5601, 0x1152), "CS", label)
                        if channel != 1:
                            ds.add_new((0x5601, 0x1150), "DS", 200)
                            ds.add_new((0x5601, 0x1200), "DS", 0.002)
                            ds.add_new((0x5601, 0x1201), "DS", 0.1)
                        value = 10*z + t if channel == 1 else -100*channel + 10*z + t
                        ds.PixelData = np.full((2, 3), value, dtype="<i2").tobytes()
                        path = str(Path(directory) / f"{channel}-{z}-{t}.dcm")
                        ds.save_as(path, enforce_file_format=True)
                        paths.append(path)
            self.assertEqual(check_file_core(paths[0], "NMS"), (paths[0], "1.2.3#4", 0))
            data, rr, spacing, venc, meta = get_flow_data(paths, "NMS", 0, return_metadata=True)
            self.assertEqual(data.shape, (2, 3, 2, 2, 4))
            self.assertEqual((rr, spacing, venc), (1000., (1.2, 1.3, 2.), [200.] * 3))
            self.assertEqual(meta["VENCOrder"], ["LR", "AP", "FH"])
            self.assertEqual(meta["VelocityDirectionPolarityKnown"], [True, False, True])
            self.assertIn("fallback", meta["VelocityDirectionSource"][1])
            np.testing.assert_array_equal(data[0, 0, :, :, 0], [[11, 12], [21, 22]])
            expected = (np.array([-179, -279, -379]) * .002 + .1) * 200 / np.pi
            np.testing.assert_allclose(data[0, 0, 1, 0, 1:], expected, rtol=1e-6)
            spatial = derive_spatial_metadata(paths)
            self.assertEqual(spatial["SpatialOrder"], ("HF", "AP", "RL"))
            np.testing.assert_array_equal(spatial["Origin"], [2., 0., 0.])
            with self.assertRaisesRegex(ValueError, "Incomplete NMS"):
                get_flow_data(paths[:-1], "NMS", 0)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                get_flow_data(paths + paths[:1], "NMS", 0)


class SiemensMultiframeTest(unittest.TestCase):
    def test_sequence_fallback_without_series_description(self):
        sop = Dataset()
        sop.ReferencedSOPInstanceUID = "1.2.3.4"
        series = Dataset()
        series.ReferencedSOPSequence = [sop]
        evidence = Dataset()
        evidence.ReferencedSeriesSequence = [series]
        with patch("dicom2h5.converter.pydicom.dcmread") as read:
            ds = read.return_value
            del ds.SeriesDescription
            ds.ProtocolName = "DeIdentified"
            ds.pixel_array = np.zeros((25, 4, 4), dtype=np.uint16)
            ds.ReferencedImageEvidenceSequence = [evidence]
            for name in ("*fl3d1r3", "*fl3d1r4", "*fl3d1r2"):
                for image_type, component in (("T1", "MAGNITUDE"), ("VELOCITY", "PHASE"), ("VELOCITY", "MAGNITUDE")):
                    with self.subTest(name=name, image_type=image_type, component=component):
                        ds.PulseSequenceName = name
                        ds.ImageType = ["ORIGINAL", "PRIMARY", image_type, "NONE"]
                        ds.ComplexImageComponent = component
                        valid = name != "*fl3d1r2" and (image_type == "T1" or component == "PHASE")
                        expected = ("scan", "1.2.3.4", 1) if valid else None
                        self.assertEqual(check_file_core("scan", "Siemens Healthineers"), expected)


class PixelSpacingTest(unittest.TestCase):
    def test_rectangular_pixels_keep_row_column_order(self):
        for layout in ("classic", "shared", "per_frame", "top_and_shared"):
            with self.subTest(layout=layout):
                ds = Dataset()
                if layout != "classic":
                    ds.NumberOfFrames = 2
                    measures = Dataset()
                    measures.PixelSpacing = [0.8, 1.6]
                    measures.SliceThickness = 3
                    frame = Dataset()
                    frame.PixelMeasuresSequence = [measures]
                    if layout == "per_frame":
                        ds.PerFrameFunctionalGroupsSequence = [frame, frame]
                    else:
                        ds.SharedFunctionalGroupsSequence = [frame]
                if layout in ("classic", "top_and_shared"):
                    ds.PixelSpacing = [0.8, 1.6]
                    ds.SliceThickness = 3
                self.assertEqual(get_resolution_from_ds(ds), (0.8, 1.6, 3.0))
