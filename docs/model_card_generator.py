import torch
import os
import mkdocs_gen_files


def load_model_and_hyperparameters(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"))
    return checkpoint["hyper_parameters"]


def generate_model_card(model_type, checkpoint_path, model_cards_file):
    hyperparameters = load_model_and_hyperparameters(checkpoint_path)
    model_card = f"### Model Type: {model_type}\n"
    model_card += f"#### Model Path: {checkpoint_path}\n"
    model_card += (  # This line makes the table collapsible
        '??? details "Hyperparameters"\n'
    )
    model_card += "    | Hyperparameter | Value |\n"
    model_card += "    | -------------- | ----- |\n"
    for key, value in hyperparameters.items():
        model_card += f"    | {key} | {value} |\n"
    model_card += "\n"  # Add an extra newline to separate the cards
    model_cards_file.write(model_card)


model_store_path = "./model_store"

print("Current dir:", os.listdir("."))
print("Model store dir:", os.listdir(model_store_path))

with mkdocs_gen_files.open("model_cards.md", "w") as model_cards_file:
    model_cards_file.write("# Model Cards\n")  # Write the header
    for model_type in os.listdir(model_store_path):
        model_type_path = os.path.join(model_store_path, model_type)
        if os.path.isdir(model_type_path):
            for checkpoint in os.listdir(model_type_path):
                if checkpoint.endswith(".ckpt"):
                    checkpoint_path = os.path.join(model_type_path, checkpoint)
                    generate_model_card(model_type, checkpoint_path, model_cards_file)

print("Model Cards generated successfully!")
print(os.listdir("."))  # This is to check if the file has been generated
print(os.listdir("docs"))  # This is to check if the file has been generated
