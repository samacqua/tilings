#!/usr/bin/env bash
set -euo pipefail

# Adjust step if you want a finer/coarser sweep
STEP=0.001          # units of π
SCALE_START=0
SCALE_END=.2       # 2  ⇒  2 π

# # Clean any previous outputs that might interfere
# rm -f out_rot_*/tiling.png

# # Generate tilings with different rotation angles
# for angle in $(seq $SCALE_START $STEP $SCALE_END); do
#   out_dir="out_rot_${angle}"
#   echo "Running rotation-angle=${angle}π  →  output -> ${out_dir}"
#   python main.py -R "${angle}" -O "${out_dir}"
# done

# Create animation from the generated tilings
echo "Creating animation from tilings..."
python create_anim.py -i "out_rot_*/tiling.png" -o "rotation_animation.mp4" -f 30

echo "Animation complete: rotation_animation.mp4"