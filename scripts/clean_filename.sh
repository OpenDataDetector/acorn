#/bin/bash
# This script will remove all special characters from a filename

DIR=$1
cd $DIR
for FILE in *.pyg; do
    echo "$FILE" "${FILE//[^a-zA-Z0-9.]/_}"
done