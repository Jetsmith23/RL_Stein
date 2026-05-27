import gymnasium as gym
import argparse
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

def main(trainSystem=True, evaluateResults=True):
    env_id = "LunarLander-v3"

    if not trainSystem and not evaluateResults:
        print("What are you doing?...")
        return

    if trainSystem:
        # Make the vectorized environment
        vec_env = make_vec_env(env_id, n_envs=4)


        # Initialize the PPO agent
        model = PPO( policy='MlpPolicy',
                    env=vec_env,
                    learning_rate=1e-3,
                    n_steps=1024,
                    batch_size=64, # 64 
                    n_epochs=10, # ten epochs per data optimization
                    gamma=0.999, # set discount factor near 1 so that it cares about the future
                    gae_lambda=0.98, # variance versus bias in advantage calculation,
                    verbose=1,
                    tensorboard_log="./ppo_lunar_tensorboard/")

        print("Starting training process")
        model.learn(total_timesteps=500000)
        print("Training phase finished successfully!")

        # save the trained weights
        model.save("ppo_lunar_lander_model")

        # Close the vector environment
        vec_env.close()
    else:
        print("Skipping training. Loading pre-trained model.")
        try:
            model = PPO.load("ppo_lunar_lander_model")
        except FileNotFoundError:
            print("Error: Could not find 'ppo_lunar_lander_model.zip'. Set trainSystem=True first!")
            return

    # Evaluate final performance 
    if evaluateResults:
        # Do a text evaulation of the sys
        print("\nEvaluating the results!")
        nTest = 200
        evalEnv = Monitor(gym.make(env_id,render_mode="rgb_array"))
        mean_reward, std_reward = evaluate_policy(model, evalEnv, n_eval_episodes=nTest)
        print(f"\nFinal Evaluation Mean Reward for {nTest} test flights: {mean_reward} +/- {std_reward}")   
        evalEnv.close()

        print("\n Doing 3 Visual Test Flights...")

        # open visual gym
        visualEnv = gym.make(env_id, render_mode="human")

        total_flyouts = 3
        for episode in range(1, total_flyouts + 1):
            obs, _ = visualEnv.reset()
            
            terminated = False
            truncated = False
            episode_reward = 0

            print(f" Starting Flight #{episode}")

            while not (terminated or truncated):

                # predict the best action
                action, _states = model.predict(obs, deterministic=True)

                # step through the environment
                obs, reward, terminated, truncated, _ = visualEnv.step(action)
                episode_reward += reward
                
            print(f" Flight #{episode} Finished! Total Score: {episode_reward:.2f}")

        print(f"All tests finished. Closing window.")
        visualEnv.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a PPO agent on LunarLander-v3.")
    
    # Add flag options
    parser.add_argument("--train", action="store_true", help="Train the PPO agent from scratch.")
    parser.add_argument("--no-eval", action="store_false", dest="evaluate", help="Skip the 200 silent evaluation flights.")
    
    # Parse incoming command line options
    args = parser.parse_args()
    main(trainSystem=args.train, evaluateResults=args.evaluate)