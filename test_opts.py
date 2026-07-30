import pycolmap

print("--- ImageReaderOptions attributes ---")
ro = pycolmap.ImageReaderOptions()
for attr in dir(ro):
    if not attr.startswith("_"):
        print("  ", attr)

print("--- FeatureExtractionOptions attributes ---")
feo = pycolmap.FeatureExtractionOptions()
for attr in dir(feo):
    if not attr.startswith("_"):
        print("  ", attr)

print("\n--- feo.sift attributes ---")
for attr in dir(feo.sift):
    if not attr.startswith("_"):
        print("  ", attr)
