import torch
import os
import mkdocs_gen_files


def load_model_and_hyperparameters(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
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

print("Current dir:", os.listdir("."))
print("Model store dir:", os.listdir(model_store_path))

# Initialize an empty list to store the full paths to the checkpoint files
checkpoints = []

# Walk through the model store directory to find all .ckpt files
for root, dirs, files in os.walk(model_store_path):
    for checkpoint in files:
        if checkpoint.endswith(".ckpt"):
            full_checkpoint_path = os.path.join(
                root, checkpoint
            )  # Construct the full path
            checkpoints.append(full_checkpoint_path)  # Append the full path to the list

print("Checkpoints:", checkpoints)

with mkdocs_gen_files.open("docs/ModelCards.md", "w") as model_cards_file:
    model_cards_file.write("# Model Cards\n")  # Write the header
    for full_checkpoint_path in checkpoints:
        print("Generating", full_checkpoint_path)
        generate_model_card(
            full_checkpoint_path, model_cards_file
        )  # Pass the full path to the function
