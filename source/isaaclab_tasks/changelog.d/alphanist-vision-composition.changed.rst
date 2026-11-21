* Shared the measured AlphaNIST vision scene across all camera task entry points,
  retaining explicit legacy camera and layout presets. Kept panorama rendering
  under the task renderer package and added the Newton OptiX camera selection.
* Declared the lab lighting and floor as USD scene assets using standard spawners;
  reused native clone planning for panorama selection and renderer light partitioning.
* Declared camera renderer, floor, and lighting alternatives directly through scene and camera preset configs.
