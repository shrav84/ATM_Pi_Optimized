import time

def state_machine(shared_state, lock, stop_flag):
    prev_state = None

    while not stop_flag["stop"]:
        with lock:
            state = shared_state["system_state"]
            faces = shared_state["face_count"]
            interaction = shared_state["interaction"]
            weapon = shared_state["weapon_detected"]

        if state != prev_state:
            print(f"[STATE] {prev_state} → {state}")
            prev_state = state

        # ---------------- IDLE ----------------
        if state == "IDLE":
            if faces > 0:
                with lock:
                    shared_state["system_state"] = "PASSIVE_SURVEILLANCE"

        # -------- PASSIVE SURVEILLANCE --------
        elif state == "PASSIVE_SURVEILLANCE":
            if interaction:
                with lock:
                    shared_state["system_state"] = "INTERACTION_STARTED"

        # -------- INTERACTION STARTED --------
        elif state == "INTERACTION_STARTED":
            if faces == 1:
                with lock:
                    shared_state["system_state"] = "IDENTITY_VERIFIED"

        # -------- IDENTITY VERIFIED --------
        elif state == "IDENTITY_VERIFIED":
            with lock:
                shared_state["session_allowed"] = True
                shared_state["system_state"] = "SESSION_ACTIVE"

        # -------- SESSION ACTIVE --------
        elif state == "SESSION_ACTIVE":
            if faces > 1 or weapon:
                with lock:
                    shared_state["system_state"] = "SECURITY_INTERRUPT"

        # -------- SECURITY INTERRUPT --------
        elif state == "SECURITY_INTERRUPT":
            with lock:
                shared_state["session_allowed"] = False

        time.sleep(0.05)
