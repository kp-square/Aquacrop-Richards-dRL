import multiprocessing as mp
import random
import time


class Env:
    def __init__(self, counter):
        self.counter = counter

    def reset(self, start_count):
        self.counter = start_count

    def step(self, cmd):
        if cmd == 'inc':
            self.counter += 1
        else:
            self.counter -= 1

    def get_counter(self):
        return self.counter


def worker_process(name, start_count, command_queue, result_queue, command_reset):
    """
    Worker process (p2–p6). Listens for commands from p1 and responds accordingly.
    Commands: ('inc',), ('dec',), ('see',), ('exit',)
    """
    print('created environment')
    env = Env(start_count)
    print(f"[{name}] Started with counter = {env.get_counter()}")

    while True:
        command = command_queue.get()
        reset_count = command_reset.get()
        if command in ['inc', 'dec']:
            env.step(command)
        elif command == 'reset':
            env.reset(start_count)
        elif command == "see":
            result_queue.put((name, env.get_counter()))
        elif command == "exit":
            print(f"[{name}] Exiting.")
            break


def step(processes, action):
    """Send 'inc' or 'dec' to all worker processes."""
    if action not in ("inc", "dec"):
        raise ValueError("action must be 'inc' or 'dec'")
    for name, cmd_q, _ in processes:
        cmd_q.put(action)
    print(f"[p1] Sent '{action}' to all processes.")


def see(processes):
    """Ask all worker processes for their counter value and print results."""
    for name, cmd_q, res_q in processes:
        cmd_q.put("see")

    print("[p1] Current counters:")
    for name, cmd_q, res_q in processes:
        proc_name, counter = res_q.get()
        print(f"  {proc_name}: {counter}")


def main():
    num_workers = 5
    processes = []  # list of (name, command_queue, result_queue)
    procs = []

    # Spawn p2–p6
    for i in range(num_workers):
        name = f"p{i + 2}"
        start_count = random.randint(0, 100)
        cmd_q = mp.Queue()
        res_q = mp.Queue()

        p = mp.Process(
            target=worker_process,
            args=(name, start_count, cmd_q, res_q),
            name=name,
            daemon=True,
        )
        p.start()
        processes.append((name, cmd_q, res_q))
        procs.append(p)

    time.sleep(0.2)  # give workers a moment to start up

    print("\n--- Initial state ---")
    see(processes)

    print("\n--- Incrementing all ---")
    step(processes, "inc")
    step(processes, "inc")
    step(processes, "inc")
    see(processes)

    print("\n--- Decrementing all ---")
    step(processes, "dec")
    see(processes)

    print("\n--- Done. Shutting down workers. ---")
    for name, cmd_q, _ in processes:
        cmd_q.put("exit")
    for p in procs:
        p.join()


if __name__ == "__main__":
    main()