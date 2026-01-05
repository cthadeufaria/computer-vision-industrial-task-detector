


class Hand:
    def __init__(self, holding=False, showing=False):
        self.holding = holding
        self.showing = showing
        self.reaching = False
        self.total_time_holding = 0.
        self.last_time_holding = 0.
        self.items_held = 0

        self.inserting_probe = False
        self.removing_probe = False
        self.last_insertion_distance = 0.
        self.last_remotion_distance = 0.
        self.last_time_insertion = 0.
        self.total_time_probing = 0.
        self.probing_count = 0
        self.last_probe = 2

        self.marking = False
        self.last_marking_distance = 0.
        self.last_time_marking = 0.
        self.total_time_marking = 0.
        self.marking_count = 0
        self.last_mark = 2

    def hold_item(self, t):
        self.holding = True
        self.reaching = False
        self.last_time_holding = t

    def release_item(self, t):
        self.holding = False
        self.total_time_holding += (t - self.last_time_holding)/1000.  # Convert ms to s
        self.items_held += 1

    def show_itself(self):
        self.showing = True

    def hide_itself(self):
        self.showing = False

    def reach_piece(self):
        self.reaching = True

    def insert_probe(self, t, d, p):
        self.inserting_probe = True
        self.last_time_insertion = t
        self.last_insertion_distance = d
        self.last_probe = p

    def remove_probe(self, d):
        self.removing_probe = True
        self.inserting_probe = False
        self.last_remotion_distance = d

    def confirm_probe(self, t):
        self.removing_probe = False
        self.total_time_probing += (t - self.last_time_insertion)/1000.  # Convert ms to s
        self.probing_count += 1

    def mark(self, t, d, d_max, mark):
        self.marking = True
        self.last_time_marking = t
        self.last_marking_distance = d
        self.last_marking_distance_max = d_max
        self.last_mark = mark

    def marked(self, t):
        self.marking = False
        self.total_time_marking += (t - self.last_time_marking)/1000.  # Convert ms to s
        self.marking_count += 1

    def debug(self):
        print(
            f"Hand state - Holding: {self.holding}, Showing: {self.showing}, Reaching: {self.reaching}, Inserting probe: {self.inserting_probe}, Removing probe: {self.removing_probe}"
        )
        print(
            f"Total time holding: {self.total_time_holding:.2f}s, Total time probing: {self.total_time_probing:.2f}s, Probing count: {self.probing_count}"
        )