conda deactivate
module load anaconda3_gpu
conda env create -f gpu_environment.yml
eval "$(conda shell.bash activate gnn4itk)"
pip install -e .

