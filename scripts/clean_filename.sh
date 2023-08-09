#/bin/bash
# This script will remove all special characters from a filename

DIR=$1
for FILE in $DIR/*.pyg; do
    echo "$FILE" "${FILE//[^a-zA-Z0-9.]/_}"
done