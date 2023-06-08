#!/bin/bash

ps -ef | grep python | grep g4i-train | awk '{print $2}' | xargs kill -9

