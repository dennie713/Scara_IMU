# SCARA IMU and Encoder Motion Analysis

A two-axis SCARA motion-analysis project using IMU and encoder measurements. The project description identifies Raspberry Pi I2C acquisition with an MPU6050; the checked-in analysis scripts work with recorded data files.

## Analysis workflow
- Read IMU gyro and acceleration samples alongside motor command and encoder traces.
- Interpolate the IMU series to align it with the encoder sampling timeline.
- Filter and compare acceleration/velocity estimation methods, including adaptive Kalman, least-squares, and finite-difference approaches.
- Plot results and calculate estimation errors.

## Key files
- IMU&EncoderData.py: aligns the IMU and encoder data and compares estimation methods.
- 123.py: plots IMU and encoder signals.
- AKF.py, AKF_modify.py, AKF_modify2.py, and AKF_GLS.py: adaptive Kalman-filter variants.
- LSF.py, LAE.py, CFD.py, zero_phase_filter.py, and calError.py: estimation, filtering, and error-analysis helpers.
- data/: expected input measurements, including IMU_data8.txt and output7_first_ax3.txt.

## Run the analysis
From the repository root, install Python 3, NumPy, and Matplotlib, then run:

~~~sh
python "IMU&EncoderData.py"
~~~

The script expects the named input files under data/. Check the file paths and sampling settings in the script if your data files differ.