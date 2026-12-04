C192 Local Predictor 1.0.1

For Windows 10 or 11 x64. Choose a file, run predictions, and download results in your browser. C192 uses your computer's CPU, keeps your data on your device, and works offline.

1. Extract the entire ZIP, keeping its folder structure intact.
2. Double-click Start-C192.cmd. Your default browser opens automatically. If it does not open, copy the local address from the startup window into your browser.
3. Click Run example to try the model, or click Choose CSV to import a sensor window with 128 data rows and six columns. Download the template for the required format.
4. For your own file, select a sensor mode, review its input quality, and click Run prediction. The result shows the activity and its model score. A high score can still be wrong. Click Download results CSV to save the result.
5. To stop the local service, close the startup window or press Ctrl+C in it.

To run the app on another computer, copy the full ZIP. It includes the model, preprocessing parameters, Python, and CPU-only PyTorch. If startup reports a missing Microsoft Visual C++ runtime or DLL, double-click support\VC_redist.x64.exe to install the included runtime offline, then restart the app.

The app uses C192 / aug / seed 42 / m3-structure-v2. The sensor data, units, sampling rate, and preprocessing must match UCI HAR. If only one sensor is available, fill the other sensor's columns with 0 and select the available sensor in the app.

The example's source, license, and conversion details are in app\aps360_har\web\example-attribution.txt.
The Python license is in runtime\LICENSE.txt. Third-party Python packages include their license notices in their .dist-info directories. The Zumly license is included with the web assets. The Microsoft-signed Visual C++ Redistributable installer in support\VC_redist.x64.exe displays its terms when opened.
