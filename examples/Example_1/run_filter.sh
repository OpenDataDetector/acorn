# Script for running Example_1

echo "Starting script" >> $2

if [ $# -eq 2 ]
then
  echo "Initial Time: `date +%T`" >> $2

  ## Begin GPU Stat Reporting
  nvidia-smi --query-gpu=timestamp,name,driver_version,pstate,temperature.gpu,utilization.gpu,utilization.memory,memory.total,memory.free,memory.used --format=csv -l 60 -f $1 &
  nvpid=$!

  ## Running CommonFramework Code
  g4i-train filter_train.yaml &
  tb_eval=$!
  start=`date +%s`
  wait "$tb_eval"
  end=`date +%s`
  time_diff=$(($end-$start-18*3600))
  echo "filter_train.yaml Elapsed Time: `date -d @$time_diff +%H:%M:%S`" >> $2
  kill "$nvpid"

  echo "Final Time: `date +%T`" >> $2

else
  echo "$0: Missing arguments" >> $2
fi

echo "Exiting scipt" >> $2
