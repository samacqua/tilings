#!/bin/bash

# Create the base output directory if it doesn't exist
mkdir -p out

echo "Generating tilings for N=3 to N=100..."

# Loop from 3 to 100
START=3
END=100
B=4
for n in $(seq $START $END); do
    # Create a specific output directory for this value of N
    out_dir="out/tiling_N${n}_B${B}"
    mkdir -p "$out_dir"
    
    echo "Running with N=$n, saving to $out_dir"
    
    # Run the Python script with the specified parameters
    python main.py -N $n -B $B -R 0 -O "$out_dir" -L 0.2 -G regular

done

echo "All tilings generated successfully!"