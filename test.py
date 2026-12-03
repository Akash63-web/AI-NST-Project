
import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms
from torchvision.utils import save_image

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Neural Style Transfer using trained AdaIN decoder"
    )

    parser.add_argument("--content", type=str, required=True,
                        help="Path to content image")
    parser.add_argument("--style", type=str, required=True,
                        help="Path to style image")

    parser.add_argument(
        "--vgg",
        type=str,
        default=r"C:\Users\akash\OneDrive\Desktop\Prime\Projects\NST_Code\vgg_normalised.pth"
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default=r"experiment\content_weight_2_style_weight_3\decoder_5.pth"
    )
    parser.add_argument("--output", type=str, default="stylized_output.png")
    parser.add_argument("--size", type=int, default=512, help="Size of the output image")

    return parser.parse_args()


def load_image(path, size, device):
    transform = transforms.Compose([
        transforms.Resize(size),
        transforms.CenterCrop(size),
        transforms.ToTensor()
    ])

    with Image.open(path) as image:
        image = image.convert("RGB")
        return transform(image).unsqueeze(0).to(device)


def main():
    args = parse_arguments()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    vgg_path = Path(args.vgg)
    decoder_path = Path(args.decoder)

    if not vgg_path.is_file():
        raise FileNotFoundError(f"VGG checkpoint not found: {vgg_path}")

    if not decoder_path.is_file():
        raise FileNotFoundError(
            f"Decoder checkpoint not found: {decoder_path}"
        )

    encoder = VGGEncoder(str(vgg_path)).to(device)
    decoder = Decoder().to(device)

    decoder.load_state_dict(
        torch.load(decoder_path, map_location=device)
    )

    encoder.eval()
    decoder.eval()

    with torch.no_grad():
        content = load_image(args.content, args.size, device)
        style = load_image(args.style, args.size, device)

        content_features = encoder(content)
        style_features = encoder(style)

        alpha = 0.7  # 0 = content features, 1 = full style transfer

        target_features = adaptive_instance_normalization(
            content_features[-1],
            style_features[-1]
        )

        target_features = (
            alpha * target_features
            + (1 - alpha) * content_features[-1]
        )

        output = decoder(target_features)

        # Convert to a valid image range for saving only.
        output = output.clamp(0, 1)

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        save_image(output, str(output_path))
        print("Stylized image saved to:", output_path.resolve())


if __name__ == "__main__":
    main()
