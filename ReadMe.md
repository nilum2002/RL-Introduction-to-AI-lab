Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality
Then I used Gymnasium


Set up :

    # Clone repository
    git clone https://github.com/nilum2002/RL-Introduction-to-AI-lab.git
    
    # Create virtual environment
    python -m venv .venv
    .venv\Scripts\activate  # Windows
    # or
    source .venv/bin/activate  # macOS/Linux
    
    # Install dependencies
    pip install --upgrade pip
    pip install numpy matplotlib gymnasium


Overviwe:
<br>
Reinforcement Learning (RL) is a framework in which an agent learns to interact with an environment by maximizing cumulative rewards through trial and error.
This project implements Q-learning, an off-policy temporal difference (TD) control algorithm, on the Taxi-v3 environment from OpenAI Gym’s classic control suite.
The goal is to learn an optimal policy for picking up and dropping off passengers in the shortest possible route while avoiding penalties.


Results:
<br><img width="1920" height="967" alt="With Different Parameters" src="https://github.com/user-attachments/assets/94e06469-1d70-41c5-ade4-6308f3645191" />
<img width="1000" height="500" alt="Qlearning" src="https://github.com/user-attachments/assets/32100e02-590b-4d65-8d50-f1797f703ff4" />

