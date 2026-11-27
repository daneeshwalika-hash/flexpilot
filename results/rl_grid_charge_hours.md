# Best RL agent: grid charging by hour (val_unseen61, tariff v2)

```
Layer A, BC+PPO (150 ep), 3 seeds: grid charging 0.85 kWh/day (val_unseen61; all 91 val days: 0.72)
  share in NT hours (10-14): 87 %
hour tier kWh/day
00   ST   0.000 
01   ST   0.000 
02   ST   0.000 
03   ST   0.027 ####
04   ST   0.000 
05   ST   0.000 
06   ST   0.000 
07   ST   0.000 
08   ST   0.000 
09   ST   0.000 
10   NT   0.055 ########
11   NT   0.131 ##################
12   NT   0.270 ######################################
13   NT   0.288 ########################################
14   ST   0.000 
15   ST   0.000 
16   ST   0.000 
17   HT   0.000 
18   HT   0.000 
19   HT   0.000 
20   HT   0.000 
21   HT   0.000 
22   ST   0.041 ######
23   ST   0.041 ######

Layer B, BC+PPO (Layer B)+Shield, 3 seeds: grid charging 0.88 kWh/day (val_unseen61; all 91 val days: 0.70)
  share in NT hours (10-14): 92 %
hour tier kWh/day
00   ST   0.000 
01   ST   0.000 
02   ST   0.000 
03   ST   0.000 
04   ST   0.000 
05   ST   0.000 
06   ST   0.000 
07   ST   0.000 
08   ST   0.000 
09   ST   0.000 
10   NT   0.026 ##
11   NT   0.012 #
12   NT   0.321 ############################
13   NT   0.451 ########################################
14   ST   0.011 #
15   ST   0.000 
16   ST   0.000 
17   HT   0.000 
18   HT   0.000 
19   HT   0.000 
20   HT   0.000 
21   HT   0.000 
22   ST   0.000 
23   ST   0.055 #####

```
