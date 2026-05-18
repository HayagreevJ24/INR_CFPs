#!/bin/bash

pwd
cd ~/Desktop/INR_main

echo "What is the name of the file you want to execute (with the file extension): "
read filename
echo "What is the name of your experiment? : "
read expname
echo "Give a 1-sentence description of the purpose of execution: "
read purpose

source venv/bin/activate
python3.14 "./pyscripts/$filename" "$expname" "$purpose" >> ./logs/"$filename".out

