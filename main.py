r"""Face classification and verification CLI. Requires torch, NumPy, and Pillow.

Examples (32x32 RGB images, original data directory layout):
  python main.py train --train-dir DATA/train_data/medium \
      --val-dir DATA/validation_classification/medium --checkpoint-dir checkpoints
  python main.py evaluate --data-dir DATA/validation_classification/medium \
      --checkpoint checkpoints/epoch_45.pth
  python main.py classify --data-dir DATA/test_classification \
      --checkpoint checkpoints/epoch_45.pth --output classify_predictions.csv
  python main.py verify --data-dir DATA/test_verification \
      --trials DATA/test_trials_verification_student.txt \
      --checkpoint checkpoints/epoch_45.pth --output verify_predictions.csv

For original state dictionaries without identity names, pass --classes-dir with
the original training image folder to evaluate/classify. --checkpoint on `train`
resumes optimizer/scheduler state when available, or initializes from old weights.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader

if __package__:
    from .dataset import FaceDataset, ImageDataset, read_trials, verification_dataset
    from .model import MobileNetV2, init_weights, load_checkpoint
    from .train import predict_classify, test_classify, test_verify, train
else:
    from dataset import FaceDataset, ImageDataset, read_trials, verification_dataset
    from model import MobileNetV2, init_weights, load_checkpoint
    from train import predict_classify, test_classify, test_verify, train


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer.")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("train", "evaluate", "classify", "verify"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--batch-size", type=positive_int, default=128)
        subparser.add_argument("--workers", type=int, default=0)
        subparser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        subparser.add_argument("--checkpoint", type=Path, required=command != "train")
        if command == "train":
            subparser.add_argument("--train-dir", type=Path, required=True)
            subparser.add_argument("--val-dir", type=Path, required=True)
            subparser.add_argument("--checkpoint-dir", type=Path, required=True)
            subparser.add_argument("--epochs", type=positive_int, default=45, help="Additional epochs to train.")
            subparser.add_argument("--learning-rate", type=float, default=0.00008)
            subparser.add_argument("--weight-decay", type=float, default=5e-4)
            subparser.add_argument("--feat-dim", type=positive_int, default=2000)
        else:
            subparser.add_argument("--data-dir", type=Path, required=True)
        if command in ("evaluate", "classify"):
            subparser.add_argument("--classes-dir", type=Path, help="Training identities for an original weights-only checkpoint.")
        if command in ("classify", "verify"):
            subparser.add_argument("--output", type=Path, required=True)
        if command == "verify":
            subparser.add_argument("--trials", type=Path, required=True)
            subparser.add_argument("--threshold", type=float, default=0.5,
                                   help="Accuracy threshold, only used for labeled trials.")
    return parser


def write_predictions(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def class_mapping(args, metadata, num_classes):
    mapping = metadata.get("class_to_idx")
    if args.classes_dir is not None:
        supplied = FaceDataset(args.classes_dir).class_to_idx
        if mapping is not None and supplied != mapping:
            raise ValueError("The supplied identities differ from the checkpoint's class mapping.")
        mapping = supplied
    if mapping is None:
        raise ValueError("This checkpoint has no identity mapping; provide --classes-dir with the training identities.")
    if sorted(mapping.values()) != list(range(num_classes)):
        raise ValueError("The identity mapping does not match the checkpoint's classifier.")
    return mapping


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    device = torch.device(args.device)

    def loader(dataset, shuffle=False):
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=args.workers, pin_memory=device.type == "cuda")

    metadata = {}
    model = None
    if args.checkpoint:
        model, metadata = load_checkpoint(args.checkpoint, device)
    if args.command == "train":
        if args.learning_rate <= 0 or args.weight_decay < 0:
            parser.error("Learning rate must be positive and weight decay cannot be negative.")
        train_data = FaceDataset(args.train_dir)
        val_data = FaceDataset(args.val_dir, train_data.class_to_idx)
        if model is None:
            model = MobileNetV2(args.feat_dim, len(train_data.classes)).to(device)
            model.apply(init_weights)
        if model.linear_label.out_features != len(train_data.classes):
            raise ValueError("Training identities do not match the checkpoint's classifier size.")
        if metadata.get("class_to_idx", train_data.class_to_idx) != train_data.class_to_idx:
            raise ValueError("Training identities do not match the checkpoint's identity mapping.")
        optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate,
                                    weight_decay=args.weight_decay, momentum=0.9)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.8, patience=1, threshold=0.01)
        if "optimizer_state_dict" in metadata:
            optimizer.load_state_dict(metadata["optimizer_state_dict"])
        if "scheduler_state_dict" in metadata:
            scheduler.load_state_dict(metadata["scheduler_state_dict"])
        train(model, loader(train_data, True), loader(val_data), optimizer, scheduler,
              device, args.epochs, args.checkpoint_dir, train_data.class_to_idx,
              start_epoch=metadata.get("epoch", 0))
    elif args.command in ("evaluate", "classify"):
        mapping = class_mapping(args, metadata, model.linear_label.out_features)
        if args.command == "evaluate":
            print(test_classify(model, loader(FaceDataset(args.data_dir, mapping)), device))
        else:
            classes = [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])]
            predictions = predict_classify(model, loader(ImageDataset(args.data_dir)), device, classes)
            # Competition IDs are image names, not guessed sequential numbers.
            rows = [(Path(name).name, label) for name, label in predictions]
            if len({name for name, _ in rows}) != len(rows):
                raise ValueError("Classification image basenames must be unique for CSV IDs.")
            write_predictions(args.output, ["Id", "Category"], rows)
    else:
        trials = read_trials(args.trials)
        images, resolved = verification_dataset(args.data_dir, trials)
        predictions, metrics = test_verify(model, loader(images), device, trials, resolved, args.threshold)
        write_predictions(args.output, ["trial", "score"], predictions)
        if metrics:
            print(metrics)


if __name__ == "__main__":
    main()
