def rollout(policy, env):
    while True:
        obs, _ = env.reset()
        done = False

        t = 0
        ep_ret = 0

        while not done:
            t += 1
            action = policy(obs).detach().numpy()
            obs, rewards, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            ep_ret += rewards

        ep_len = t
        yield ep_len, ep_ret


def eval_policy(policy, env):
    for ep_num, (ep_len, ep_ret) in enumerate(rollout(policy, env)):
        _log_summary(ep_len, ep_ret, ep_num)


def _log_summary(ep_len, ep_ret, ep_num):
    ep_len = str(round(ep_len, 2))
    ep_ret = str(round(ep_ret, 2))

    print(flush=True)
    print(f"----------------- Episode #{ep_num} ------------------", flush=True)
    print(f"Episodic Length: {ep_len}", flush=True)
    print(f"Episodic Return: {ep_ret}", flush=True)
    print(f"------------------------------------------------------", flush=True)
    print(flush=True)
