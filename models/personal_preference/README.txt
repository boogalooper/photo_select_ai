Photo Select AI — personal portrait-preference model

This folder is optional.

To use the personal model trained by Group Face Picker, copy here:

  personal_preference.onnx

You may also copy personal_preference.json and training_report.md for reference;
Photo Select AI only requires the ONNX file.

The expected ONNX format is the one exported by Group Face Picker:
- input: float32 RGB NCHW, 224x224, values in [0,1]
- output: one preference score in [0,1], higher = closer to your choices

In Photo Select AI open:

  Advanced -> General / GPU -> Face scoring model

The setting is shared by Portrait and Group modes. When personal_preference.onnx
is present, the available choices are:
- Public FBP
- My model
- Public FBP + my model

If the personal model file is absent, personal modes are hidden and Public FBP
is used. If the file exists but is corrupt or incompatible, Photo Select AI
reports the problem during analysis and safely falls back to an available
preference backend or the legacy quality ranking.
