import torch
import os


def load_model_and_hyperparameters(checkpoint_path):
    checkpoint = torch.load(checkpoint_path)
    print(checkpoint)
    return checkpoint.hparams


def generate_model_card(checkpoint_path, model_cards_file):
    hyperparameters = load_model_and_hyperparameters(checkpoint_path)
    model_card = f"## Model Card for {checkpoint_path}\n"
    for key, value in hyperparameters.items():
        model_card += f"- {key}: {value}\n"
    model_card += "\n"  # Add an extra newline to separate the cards
    model_cards_file.write(model_card)


model_store_path = "./model_store"

print(os.listdir("."))

with open("docs/ModelCards.md", "w") as model_cards_file:
    model_cards_file.write("# Model Cards\n")  # Write the header
    checkpoints = [
        checkpoint
        for root, dirs, files in os.walk(model_store_path)
        for checkpoint in files
        if checkpoint.endswith(".ckpt")
    ]
    for checkpoint in checkpoints:
        print("Generating", checkpoint)
        generate_model_card(
            os.path.join(model_store_path, checkpoint), model_cards_file
        )
