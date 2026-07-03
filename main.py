import argparse
import os
import sys

os.environ['PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK'] = 'True'
import torch
from paddleocr import TextDetection

from character_classification import classify_characters, ResInceptionNet, LATIN_CHARSET, CYRILLIC_CHARSET
from character_segmentation import segment_characters
from font_creation import update_font_from_images

CLASSIFICATION_MODEL_PATH = "resources/best_ResInceptionNet_model0.8811.pth"

DETECTION_MODEL_NAME = "PP-OCRv5_mobile_det"
DETECTION_MODEL_PATH = r"resources\PP-OCRv5_mobile_det_infer"
DETECTION_MODEL = TextDetection(model_name=DETECTION_MODEL_NAME, model_dir=DETECTION_MODEL_PATH, enable_mkldnn=False)

def main():
    """
    Main function to run the full handwriting-to-font pipeline.
    Parses command-line arguments to configure the process.
    """

    parser = argparse.ArgumentParser(
        description="""
        HandFonted: A tool to generate a TrueType Font from an image of handwritten or printed characters.
        """,
        formatter_class=argparse.RawTextHelpFormatter
    )

    # --- Input and Output Arguments ---
    parser.add_argument(
        '--input-image',
        type=str,
        required=True,
        help='Path to the input image of characters.'
    )
    parser.add_argument(
        '--output-path',
        type=str,
        required=True,
        help='Path to save the final generated .ttf font file.'
    )
    
    # --- Font Related Arguments ---
    parser.add_argument(
        '--base-font',
        type=str,
        default="resources/arial.ttf",
        help='Path to a base .ttf font file template.'
    )

    parser.add_argument(
        '--font-name',
        type=str,
        default='My Font',
        help='The family name for the new font.'
    )
    parser.add_argument(
        '--font-style',
        type=str,
        default='Regular',
        help='The style name for the new font.'
    )
    parser.add_argument(
        '--thickness',
        type=int,
        default=100,
        help='Desired stroke thickness (only for handwritten mode). Default: 100.'
    )
    parser.add_argument(
        '--smoothing',
        type=float,
        default=1.0,
        help='Smoothing level for character edges (0.0 to 2.0+). Default: 1.0.'
    )
    
    # --- New Arguments for Cyrillic and Printed Mode ---
    parser.add_argument(
        '--charset',
        type=str,
        choices=['latin', 'cyrillic'],
        default='cyrillic',
        help='Character set to use. Default: cyrillic.'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['handwritten', 'printed'],
        default='handwritten',
        help='Mode: "handwritten" (skeletonizes) or "printed" (keeps original thickness). Default: handwritten.'
    )
    parser.add_argument(
        '--sort-method',
        type=str,
        choices=['model', 'alphabetical'],
        default='alphabetical',
        help='Sorting: "model" (use NN) or "alphabetical" (maps images to alphabet L-to-R). Default: alphabetical.'
    )
    parser.add_argument(
        '--seg-method',
        type=str,
        choices=['detect', 'simple'],
        default='detect',
        help='Segmentation: "detect" (PaddleOCR) or "simple" (Blob detection). Default: detect.'
    )
    parser.add_argument(
        '--dilation',
        type=int,
        default=0,
        help='Dilation iterations to merge broken characters (0-3). Default: 0.'
    )
    parser.add_argument(
        '--no-split',
        action='store_true',
        help='Disable automatic splitting of wide character blocks.'
    )
    parser.add_argument(
        '--manual-map',
        type=str,
        default=None,
        help='Manual character mapping (e.g., "АБВГ..."). Overrides sort-method.'
    )

    # --- Intermediate File Arguments ---
    parser.add_argument(
        '--intermediate-dir',
        type=str,
        default='',
        help='Directory to save intermediate classified character images.'
    )

    args = parser.parse_args()

    # --- Initialize Model based on charset ---
    num_classes = len(CYRILLIC_CHARSET) if args.charset == 'cyrillic' else len(LATIN_CHARSET)
    classification_model = ResInceptionNet(num_classes=num_classes)
    
    try:
        classification_model.load_state_dict(torch.load(CLASSIFICATION_MODEL_PATH, map_location=torch.device('cpu')))
        print(f"[*] Loaded model: {CLASSIFICATION_MODEL_PATH}")
    except Exception as e:
        print(f"⚠️ Warning: Could not load classification model: {e}")
        print("[*] Continuing with uninitialized model (classification may be random).")

    # --- Ensure output directories exist ---
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    if args.intermediate_dir:
        os.makedirs(args.intermediate_dir, exist_ok=True)


    # --- Start the Pipeline ---
    print(f"🚀 Starting HandFonted pipeline ({args.charset} charset, {args.mode} mode)...")
    print(f"[*] Input Image: {args.input_image}")

    # 1. Segment Characters
    print("\n[Step 1/3] Segmenting characters from image...")
    list_of_char_images = segment_characters(
        args.input_image, 
        det_model=DETECTION_MODEL,
        method=args.seg_method,
        dilation_iterations=args.dilation,
        allow_splitting=not args.no_split
    )

    if not list_of_char_images:
        print("\n❌ Error: No characters were segmented.")
        sys.exit(1)
    
    print(f"✅ Found {len(list_of_char_images)} potential characters.")

    # 2. Classify Characters
    print("\n[Step 2/3] Classifying segmented characters...")
    char_images = classify_characters(
        list_of_char_images, 
        model=classification_model, 
        OUTPUT_PATH=args.intermediate_dir,
        charset=args.charset,
        sort_method=args.sort_method,
        manual_map=args.manual_map
    )
    
    if not char_images:
        print("\n❌ Error: Character classification failed.")
        sys.exit(1)

    print(f"✅ Classified {len(char_images)} characters.")
    for char_val, _ in char_images[:10]: # Show first 10 for brevity
        print(f"   - Assigned character: '{char_val}'")
    if len(char_images) > 10:
        print(f"   ... and {len(char_images) - 10} more.")

    # 3. Create Font
    print("\n[Step 3/3] Generating the font file...")
    update_font_from_images(
        font_path=args.base_font,
        char_image_list=char_images,
        output_path=args.output_path,
        desired_thickness=args.thickness,
        new_family_name=args.font_name,
        new_style_name=args.font_style,
        use_skeleton=(args.mode == 'handwritten'),
        smoothing=args.smoothing
    )

    print(f"\n🎉 Success! Font '{args.font_name}' was created successfully.")
    print(f"[*] Your new font is saved at: {os.path.abspath(args.output_path)}")


if __name__ == "__main__":
    main()
