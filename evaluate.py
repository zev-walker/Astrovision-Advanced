import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, ConfusionMatrixDisplay
from zoobot.pytorch.training import finetune
from train import (download_dataset, load_and_split, get_transforms,
                   GalaxyDataset, CLASS_NAMES, BATCH_SIZE)

def main():
    download_dataset()
    _, _, val_images, val_labels = load_and_split()
    _, val_tf = get_transforms()
    loader = DataLoader(GalaxyDataset(val_images, val_labels, val_tf),
                        batch_size=BATCH_SIZE)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = finetune.FinetuneableZoobotClassifier.load_from_checkpoint(
        "model/zoobot_finetuned.ckpt", map_location=device
    )
    model.to(device).eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            logits = model(batch["image"].to(device))
            y_pred += logits.argmax(dim=1).cpu().tolist()
            y_true += batch["label"].tolist()

    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3)
    print(report)
    with open("report.txt", "w") as f:
        f.write(report)

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=CLASS_NAMES,
        cmap="Blues", xticks_rotation=45
    )
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)

if __name__ == "__main__":
    main()
