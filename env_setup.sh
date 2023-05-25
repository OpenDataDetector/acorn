module load python 

if [ $NERSC_HOST = cori ]; then
    module load cgpu
    conda activate cori_torch
else 
    conda activate py38torch113pyg22
fi