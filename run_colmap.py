import os
import sys
import shutil
import pycolmap

def run_pycolmap(source_path, max_dim=1200, max_features=4000):
    print(f"Running pycolmap on dataset: {source_path} (Max memory image size: {max_dim}px, Max features: {max_features})")
    
    images_dir = os.path.join(source_path, "images")
    sparse_dir = os.path.join(source_path, "sparse", "0")
    db_path = os.path.join(source_path, "database.db")

    os.makedirs(images_dir, exist_ok=True)
    os.makedirs(sparse_dir, exist_ok=True)

    # Move any image files directly in source_path into images/ folder
    for f in os.listdir(source_path):
        if f.lower().endswith(('.jpg', '.png', '.jpeg')) and os.path.isfile(os.path.join(source_path, f)):
            shutil.move(os.path.join(source_path, f), os.path.join(images_dir, f))

    if os.path.exists(db_path):
        os.remove(db_path)

    print("Step 1/3: Extracting SIFT features (downsampled in memory for COLMAP)...")
    reader_opts = pycolmap.ImageReaderOptions()
    reader_opts.camera_model = "OPENCV"
    
    extract_opts = pycolmap.FeatureExtractionOptions()
    extract_opts.max_image_size = max_dim
    extract_opts.sift.max_num_features = max_features
    extract_opts.sift.first_octave = 0

    pycolmap.extract_features(
        database_path=db_path, 
        image_path=images_dir, 
        reader_options=reader_opts,
        extraction_options=extract_opts
    )

    print("Step 2/3: Exhaustive feature matching...")
    pycolmap.match_exhaustive(database_path=db_path)

    print("Step 3/3: Incremental mapping (Structure-from-Motion)...")
    maps = pycolmap.incremental_mapping(database_path=db_path, image_path=images_dir, output_path=os.path.join(source_path, "sparse"))

    if not maps or 0 not in maps:
        print("Error: COLMAP failed to reconstruct a sparse point cloud.")
        sys.exit(1)

    # Export sparse model to text format for compatibility
    maps[0].write_text(sparse_dir)
    print(f"\nCOLMAP reconstruction successfully finished and saved to {sparse_dir}!")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python run_colmap.py <source_path>")
        sys.exit(1)
    run_pycolmap(sys.argv[1])
