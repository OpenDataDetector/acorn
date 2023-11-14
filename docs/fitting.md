# Run Tracking in Athena 21.9

## Introduction

These are the instructions on how to run the tracking reconstruction on Cori/Perlmutter. Instructions for generating upgrade data can be found at [Instructions for Cori](https://www.notion.so/Instructions-for-Cori-7d824d5fcf784480969ac75798ef765b?pvs=21) 

## Instructions

August 25, 2022 First version

1. Setup ATLAS software environment

```bash
source /global/cfs/projectdirs/atlas/scripts/setupATLAS.sh && setupATLAS -c centos7+batch
```

1. In a clean directory, setup the Athena release

```bash
asetup 21.9.26,Athena
```

1. Fully check out the Athena package (it is slow)

```bash
git clone https://gitlab.cern.ch/xju/athena.git
```

1. Checkout the branch (it is slow)

```bash
cd athena && git checkout -b xju/exatrkx-rel21.9 origin/xju/exatrkx-rel21.9 && cd -
```

1. Prepare the filtering package, `package_filters.txt` outside of `athena`, with the following content:

```jsx
+ InnerDetector/InDetExample/InDetRecExample
+ InnerDetector/InDetExample/InDetSLHC_Example
+ InnerDetector/InDetRecTools/InDetRecToolInterfaces
+ InnerDetector/InDetRecTools/SiGNNTrackFinderTool
+ InnerDetector/InDetRecAlgs/SiSPGNNTrackMaker
+ InnerDetector/InDetRecEvent/InDetPrepRawData
+ InnerDetector/InDetValidation/InDetPhysValMonitoring
+ Tracking/TrkDumpAlgs
- .*
```

In this way, we will only compile the listed packages

1. Then build

```bash
mkdir build && cd build
```

```bash
cmake -DATLAS_PACKAGE_FILTER_FILE=../package_filters.txt \
   ../athena/Projects/WorkDir && make
```

To use the updated packages

```bash
source x86_64-centos7-gcc62-opt/setup.sh
```

1. Then change to another clean directory for running the job. Here download the input files from google drive: [`https://drive.google.com/file/d/1ODAnvti_xrb_-blK8kbCz7VQq-hQ6o0q/view?usp=sharing`](https://drive.google.com/file/d/1ODAnvti_xrb_-blK8kbCz7VQq-hQ6o0q/view?usp=sharing)

```bash
cd .. && mkdir run && cd run 
```

1. Create a soft link to the job option in the `build` directory, `build/x86_64-centos7-gcc62-opt/jobOptions/InDetRecExample/jobOptions_Standalone.py`

```bash
ln -s ../build/x86_64-centos7-gcc62-opt/jobOptions/InDetRecExample/jobOptions_Standalone.py
```

1. Then run the job and save printout in a log file

```bash
athena jobOptions_Standalone.py 2>&1 | tee log.txt
```

## Change the jobOption

### Different track finding

The default is to run the GNN4Tracking. One can switch to CKF for tracking by changing the following

```python
# --- uncomment to change the default of one of the following options:
InDetFlags.doNewTracking          = False
InDetFlags.doGNNTracking          = True
```

to:

```python
# --- uncomment to change the default of one of the following options:
InDetFlags.doNewTracking          = True
InDetFlags.doGNNTracking          = False
```

## Disable the track dumping algorithm

Comment on the following:

```python
## Add tracking dumping algorithm
from TrkDumpAlgs.TrkDumpAlgsConf import DumpObjects
topSequence += DumpObjects(name = "DumpObjects")
```

<!-- Make an iframe to show a video -->

<iframe src="https://cernbox.cern.ch/s/DI5CDbudBNBUgBf" width="640" height="480" frameborder="0" allowfullscreen="allowfullscreen"></iframe>