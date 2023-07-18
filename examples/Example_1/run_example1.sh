# Script for running Example_1

echo "Starting script" >> $1

if [ $# -eq 1 ]
then
  echo "Initial Time: `date +%T`" >> $1

  ## Begin GPU Stat Reporting

  #nvidia-smi --query-gpu=timestamp,name,driver_version,pstate,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used --format=csv -l 60 -f $1 & 
  #nvpid=$!

  ## Running CommonFramework Code

  ## Data Reader

  #start=`date +%s`
  #g4i-infer data_reader.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "data_reader.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## Module Map Inference

  start=`date +%s`
  g4i-infer module_map_infer.yaml
  end=`date +%s`
  time_diff=$(($end-$start-18*3600))
  echo "module_map_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $1

  ## Module Map Evaluation

  #start=`date +%s`
  #g4i-eval module_map_eval.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "module_map_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## GNN Train
  
  #start=`date +%s`
  #g4i-train gnn_train.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "gnn_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## GNN Inference

  #start=`date +%s`
  #g4i-infer gnn_infer.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "gnn_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## GNN Evaluate

  #start=`date +%s`
  #g4i-eval gnn_eval.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "gnn_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## Track Building Inference

  #start=`date +%s`
  #g4i-infer track_building_infer.yaml
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "track_building_infer.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2

  ## Track Building Evaluate

  #g4i-eval track_building_eval.yaml &
  #tb_eval=$!
  #start=`date +%s`
  #wait "$tb_eval"
  #end=`date +%s`
  #time_diff=$(($end-$start-18*3600))
  #echo "track_building_eval.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2
  #kill "$nvpid"

  echo "Final Time: `date +%T`" >> $1

else
  echo "$0: Missing arguments" >> $1
fi

echo "Exiting scipt" >> $1
