# SSJT
Simulation of San Jose Traffic

Datasets/Simulation Used: 
<br/>[SUMO (simulation of Urban MObility)](https://sumo.dlr.de/docs/index.html)

To try the simulation yourself, you can download [SUMO](https://sumo.dlr.de/releases/1.21.0/sumo-win64-1.21.0.msi).
<br/> You can follow the instruction in the [SUMO documentation](https://sumo.dlr.de/docs/Tutorials/OSMWebWizard.html) on how to generate a selection of the map and run it in the SUMO-gui.
<br/> If you would like to test our simulation, please make sure you have the [road_simulation.sumocfg](data/road_simulation.sumocfg) file and the [sumo_file](data/sumo_file) folder in the same directory.

The conda environment is stored under [260_project_environment.yml](config/260_project_environment.yml)

# One time setup
````
conda env create -f 260_project_environment.yml -n EnvName
````

# Everytime setup and cleanup
````
conda activate EnvName
````

Do this when done:
````
conda deactivate
````

Updating the conda environment file:
````
conda env export > 260_project_environment.yml
````

# Run the code

Ensure that you are in the src directory before running the code.
<br/> Run the code below to display the instructions on the command prompt

````
python CMPE260_DQN.py -h
````

<br/> After running the code above, you should see something like this. 
![image](https://github.com/user-attachments/assets/d44b20bd-0564-4c8e-a153-116ee1e5bc9a)

<br/> The --model parameter is required, so running the code without specifying it will result in an error as shown in the image below.

![image](https://github.com/user-attachments/assets/336ed7b3-5d71-410c-af98-ee76575600e9)

## DQN
<br/> To test the DQN model, run the code below to verify if it functions correctly. If you see the image below, it means the code is working properly and the SUMO GUI should pop up.
<br/> Completing the entire process and obtaining the results should take approximately 15 to 20 minutes on a machine with a 6GB GPU.
````
python CMPE260_DQN.py --mode gui --model DQN --episodes 100 --scale 2.5
````

![image](https://github.com/user-attachments/assets/c88caea9-2b7e-4053-8f21-b978f812c774)

<br/>For non-GUI version (DQN):
````
python CMPE260_DQN.py --mode nogui --model DQN --episodes 100 --scale 2.5
````

## PPO
<br/> To test the PPO model, run the code below to verify if it functions correctly. If you see the image below, it means the code is working properly and the SUMO GUI should pop up.
<br/> Completing the entire process and obtaining the results should take approximately 15 to 20 minutes on a machine with a 6GB GPU.
````
python CMPE260_DQN.py --mode gui --model PPO --episodes 100 --scale 2.5
````

<br/>For non-GUI version (PPO):
````
python CMPE260_DQN.py --mode nogui --model PPO --episodes 100 --scale 2.5
````

## Results
Once the training is complete, for each model, you will receive a results CSV file, a PKL file containing the saved model and two plots: a total rewards plot and an average waiting time plot.
</br> For DQN, outputs are saved to [save/model-DQN/results.csv](save/model-DQN/results.csv) and [save/model-DQN/dqn_agent_model.pkl](save/model-DQN/dqn_agent_model.pkl)
</br> Plots are saved to [save/model-DQN/total_rewards_plot.png](save/model-DQN/total_rewards_plot.png) and [save/model-DQN/avg_waiting_times_plot.png](save/model-DQN/avg_waiting_times_plot.png)

</br> For PPO, outputs are saved to [save/model-PPO/results.csv](save/model-PPO/results.csv) and [save/model-PPO/ppo_agent_model.pkl](save/model-PPO/ppo_agent_model.pkl)
</br> Plots are saved to [support/PPO_total_rewards_plot.png](support/PPO_total_rewards_plot.png) and [support/PPO_avg_waiting_times_plot.png](support/PPO_avg_waiting_times_plot.png)

## Examine the results
Look at [save/model-DQN/results.csv](save/model-DQN/results.csv). 
It should look like this:

| Episode  | Total Reward |  Avg Waiting Time |
| ------------- | ------------- | ------------- |
| 1 | 1136.22  | 10.96  |
| 2  | 1278.93  | 11.13  |

Look at [save/model-DQN/total_rewards_plot.png](save/model-DQN/total_rewards_plot.png). 
It should look like this:
![total_rewards_plot](https://github.com/user-attachments/assets/c5bbc3a8-b59e-48f4-b2b7-ed6879210020)

Look at [save/model-DQN/avg_waiting_times_plot.png](save/model-DQN/avg_waiting_times_plot.png).
It should look like this:
![avg_waiting_times_plot](https://github.com/user-attachments/assets/7dfc4aec-77b8-466d-9d15-7d3a47e66c5d)





