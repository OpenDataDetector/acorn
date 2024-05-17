#!/usr/bin/env python 
"""Remove all file prefixes if root: is there for the third column in the input file"""

def change_uncorr(input_file, output_file):
    with open(input_file, "r") as f:
        lines = f.readlines()

    with open(output_file, "w") as f:
        for line in lines:
            if "root:" in line:
                items = line.split()
                filename = items[3].split("/")[-1]
                items[3] = filename
                line = " ".join(items) + "\n"
            f.write(line)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", type=str)
    parser.add_argument("output_file", type=str)
    args = parser.parse_args()

    change_uncorr(args.input_file, args.output_file)
