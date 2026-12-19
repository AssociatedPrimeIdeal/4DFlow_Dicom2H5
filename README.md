# 4DFlow_Dicom2H5
Converting 4D flow MRI DICOM to HDF5 file

## Install

```bash
pip install .
```

## Usage

After installation, use the console command:

```bash
dicom2h5 --dicom-path <path_to_dicom_directory> --data-save-path <path_to_save_h5_file>
```

You can also run it as a module:

```bash
python -m dicom2h5 --dicom-path <path_to_dicom_directory> --data-save-path <path_to_save_h5_file>
```

The legacy script entry point is still kept for compatibility:

```bash
python Dicom2H5.py --dicom_path <path_to_dicom_directory> --data_save_path <path_to_save_h5_file>
```

## Code Explanation
The code will recursively search for all subfolders and files under the specified dicom_path, storing all identified 4D flow sequences in a single HDF5 file. The resulting matrix dimensions will be X, Y, Z, T, V, where:

X, Y, Z represent spatial dimensions.

T represents the temporal dimension.

V represents the velocity encoding dimension.

Different sequences will be stored in the HDF5 file using distinct UIDs as keys.

Each sequence group is the native contract consumed by AutoFlow and H52Dicom:

```text
mag          XYZT (magnitude)
flow         XYZT3 (velocity channels, cm/s)
RR           cardiac interval in ms
Resolution   row spacing, column spacing, slice thickness (mm)
VENC         three velocity-encoding values in cm/s
VENCOrder    three directed labels such as RL, PA, FH
SpatialOrder three directed spatial-axis labels derived from ImageOrientationPatient
Origin       DICOM patient-LPS origin
patient/     PatientName, PatientID, age, sex, height, and weight
scanner/     Institution, address, station, manufacturer, model, and device details
acquisition/ Modality, body part, study/series description, and protocol
```

`VENCOrder` is parsed directly from DICOM velocity metadata (including vendor
private fields). `SpatialOrder` follows the source array axes and is inferred
from DICOM orientation and slice positions. Geometry and standard patient,
institution, scanner, and acquisition fields are retained in each sequence
group for downstream conversion and audit.

The first two array axes are the DICOM pixel row and column. For example,
`PixelSpacing = [0.8, 1.6]` gives `Resolution[:2] = [0.8, 1.6]` in the H5.
Earlier conversions reversed these values when reading top-level
`PixelSpacing`. Reconvert affected non-square acquisitions from the source
DICOM into a new H5 file.

For Siemens multiframe exports missing a series description or protocol name,
the fallback recognizes `3d1r3` and `3d1r4` in `PulseSequenceName`. It groups
T1 magnitude and VELOCITY phase images by their referenced series. Verify
velocity polarity if de-identification removed the private encoding labels.

### Neusoft (NMS) FlowQuant

Supply the directory containing all four classic single-frame sets. The
converter groups them by frame of reference and acquisition number. It keeps
the stored magnitude and assembles the three signed phase differences using
private slice and cardiac indices `(5601,1110)` and `(5601,1118)`. The slice
spacing comes from patient positions. Each channel must cover the full
declared slice × phase grid exactly once after SOP deduplication.

Velocity in cm/s is `(pixel * scale + offset) * VENC / pi`. NMS stores the
scale and offset in `(5601,1200/1201)` and VENC in `(5601,1150)`. The
converter preserves the direction in `(5601,1152)`. If it is absent, SETs
2, 3 and 4 in `(5601,1122)` default to `RL`, `AP` and `FH` respectively.
Check polarity against a known flow direction before quantitative analysis.

Other supported vendors include Siemens, Philips, GE, and UIH.
