# Best RL agent: grid charging by hour (val, 91 days, tariff v2)

```
Layer A, BC+PPO (150 ep), 3 seeds: grid charging 0.72 kWh/day
  share in NT hours (10-14): 83 %
hour tier kWh/day
00   ST   0.000 
01   ST   0.052 #######
02   ST   0.000 
03   ST   0.018 ###
04   ST   0.000 
05   ST   0.000 
06   ST   0.000 
07   ST   0.000 
08   ST   0.000 
09   ST   0.000 
10   NT   0.037 #####
11   NT   0.088 ############
12   NT   0.181 #########################
13   NT   0.291 ########################################
14   ST   0.000 
15   ST   0.000 
16   ST   0.000 
17   HT   0.000 
18   HT   0.000 
19   HT   0.000 
20   HT   0.000 
21   HT   0.000 
22   ST   0.027 ####
23   ST   0.027 ####

Layer B, BC+PPO (Layer B)+Shield, 3 seeds: grid charging 0.70 kWh/day
  share in NT hours (10-14): 89 %
hour tier kWh/day
00   ST   0.000 
01   ST   0.000 
02   ST   0.000 
03   ST   0.000 
04   ST   0.017 ##
05   ST   0.000 
06   ST   0.000 
07   ST   0.000 
08   ST   0.000 
09   ST   0.000 
10   NT   0.017 ##
11   NT   0.008 #
12   NT   0.239 ##########################
13   NT   0.365 ########################################
14   ST   0.008 #
15   ST   0.003 
16   ST   0.000 
17   HT   0.000 
18   HT   0.000 
19   HT   0.000 
20   HT   0.000 
21   HT   0.000 
22   ST   0.000 
23   ST   0.046 #####

```
