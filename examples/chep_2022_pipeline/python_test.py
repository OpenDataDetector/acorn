"""
This script just takes a value from the command line and prints it back out
"""

import argparse

parser = argparse.ArgumentParser(description='Process some integers.')
parser.add_argument('integers', metavar='N', type=int, nargs='+',
                    help='an integer for the accumulator')

args = parser.parse_args()
print("First output:", args.integers)

# Wait for 2 minutes
import time
print("Sleeping for 2 minutes...")
time.sleep(120)

print("Second output:", args.integers)