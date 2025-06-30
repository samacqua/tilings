import os
import glob
import argparse
import cv2
import numpy as np
from PIL import Image

from svg2png import convert


def get_files(pattern):
    matching_files = glob.glob(pattern, recursive=True)

    # Extract the number after 'N' and sort based on that
    def get_number(filename):
        # Find the part that has N followed by digits
        import re
        match = re.search(r'N(\d+)', filename)
        if match:
            return int(match.group(1))
        return 0  # Default value if no match is found

    return sorted(matching_files, key=get_number)
def create_video_from_images(fnames, output_file, fps):
    """
    Create an MP4 video from images matching the specified pattern.
    
    Args:
        image_pattern (str): Glob pattern to match image files
        output_file (str): Name of the output video file
        fps (float): Frames per second
    """
    # Get all files matching the pattern

    # Check the first image to get dimensions
    first_img = cv2.imread(fnames[0])
    height, width, _ = first_img.shape
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 codec
    video_writer = cv2.VideoWriter(output_file, fourcc, fps, (width, height))
    
    # Process each image
    for img_file in fnames:
        print(f"Adding {img_file}")
        img = cv2.imread(img_file)
        
        # Ensure image is the correct size
        if img.shape[0] != height or img.shape[1] != width:
            img = cv2.resize(img, (width, height))
            
        video_writer.write(img)
    
    # Release resources
    video_writer.release()
    print(f"Video created: {output_file}")

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description="Create a video from images matching a pattern")
    parser.add_argument("--input", "-i", default="web_debug/*.png", 
                        help="Pattern to match image files (e.g., 'out_rot_*/tiling.png') (default: web_debug/*.png)")
    parser.add_argument("--output", "-o", default="output.mp4", help="Output video file path (default: output.mp4)")
    parser.add_argument("--fps", "-f", type=float, default=10.0, help="Frames per second (default: 10.0)")
    parser.add_argument("--size", "-s", type=float, default=1028.0, help="SxS size to convert SVG images to.")
    
    # Parse arguments
    args = parser.parse_args()
    
    # If output doesn't end with .mp4, add it
    if not args.output.lower().endswith('.mp4'):
        args.output += '.mp4'
    
    # Get files.
    files = get_files(pattern=args.input)
    if not files:
        print("No files -- returning.")
        return
    print(f"Got {len(files)} files")
    
    # Convert from svg.
    if args.input.endswith(".svg"):
        for i, fname in enumerate(files):
            convert(fname, args.size)
            files[i] = fname.replace(".svg", ".png")

    create_video_from_images(files, args.output, args.fps)

if __name__ == "__main__":
    main()
