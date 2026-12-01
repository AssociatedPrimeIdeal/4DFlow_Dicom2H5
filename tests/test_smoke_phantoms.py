import unittest

from pydicom.dataset import Dataset

from dicom2h5.converter import get_resolution_from_ds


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
