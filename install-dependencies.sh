#!/bin/bash

cd external/cosserat
DIR="install"
if [ -d "$DIR" ]; then
    echo "Directory $DIR exists. Removing it..."
    rm -rf "$DIR"
else
    echo "No build directory found."
fi
./install.sh install
