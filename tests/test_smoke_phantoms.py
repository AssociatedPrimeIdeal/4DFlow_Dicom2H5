import unittest
from unittest.mock import patch

import numpy as np

from pydicom.dataset import Dataset

from dicom2h5.converter import check_file_core, get_resolution_from_ds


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
