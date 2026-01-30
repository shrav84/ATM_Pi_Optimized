def wait_for_security_clear(self):
    with self.lock:
        if self.security_state["initial_clear"]:
            self.show_card_insert_screen()
            return

    self.root.after(300, self.wait_for_security_clear)