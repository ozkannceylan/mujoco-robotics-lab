# Human model: Microsoft Rocketbox "Delivery_Male_01", relaxed arms

- Source: Microsoft Rocketbox Avatar Library, https://github.com/microsoft/Microsoft-Rocketbox
- Avatar FBX: https://github.com/microsoft/Microsoft-Rocketbox/blob/master/Assets/Avatars/Professions/Delivery_Male_01/Export/Delivery_Male_01.fbx
- Textures: .../Assets/Avatars/Professions/Delivery_Male_01/Textures/m112_body_color.tga, m112_head_color.tga
- Base pose: Assets/Animations/all_animations_max_motextr_static/m_idle_neutral_01.max.fbx, frame 60
- License: MIT License, Copyright (c) 2020 Microsoft (see LICENSE_ROCKETBOX_MIT.md). Keep this notice with the files.
- Chosen by Ozkan on 23 Dec 2026 for the Drawerrr challenge renders.

## Pose adjustment
- The idle animation keeps the upper arms about 46 degrees out from vertical (a light A-pose).
- In Blender (bpy 5.0.1), after applying the idle pose, each arm was relaxed with swing rotations:
  - Bip01 L/R UpperArm: swung down to about 8 degrees out from vertical, slight forward lean.
  - Bip01 L/R Forearm: swung to about 4 degrees out from vertical, slight forward bend.
  - Bip01 L/R Hand: aligned with the forearm direction.
- Limb direction was measured from each bone head to its child bone head (Biped bone tails do not point at the child joint).
- Result: arms hang naturally beside the thighs with a small visible gap, no clipping into the jeans, shoulders smooth.

## Conversion
- FBX to OBJ, Z-up, feet at z = 0, centered in x/y, meters. Split per material: person_body, person_head.
- Textures TGA -> PNG, 1024x1024.

## Geometry (as staged)
- Height 1.814 m (top of beanie). Feet z = 0.000. Faces -Y in its own frame (toward the robot when standing at +Y).
- Bounding box: x -0.300..0.303 m, y -0.168..0.159 m (body mesh; head mesh within), z 0.000..1.814 m.
- Wrist joints at about x +/-0.27 m, z 0.88 m; shoulder joints at about x +/-0.21 m, z 1.43 m.
- About 6,800 triangles.
