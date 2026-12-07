"""Map the shared DVL device clock into ROS time without requiring NTP."""


class MeasurementClock:
    def __init__(self):
        self.offset_ns = None
        self.last_receive_ns = None
        self.source_stamps = {}
        self.output_stamps = {}

    def stamp(self, stream, source_ns, receive_ns, transmit_ns=None):
        if receive_ns <= 0 or source_ns <= 0:
            raise ValueError('DVL measurement timestamp must be positive')
        if self.last_receive_ns is not None and receive_ns < self.last_receive_ns:
            self.__init__()  # A ROS clock reset starts a new mapping epoch.
        self.last_receive_ns = receive_ns
        previous = self.source_stamps.get(stream)
        if previous is not None and source_ns <= previous:
            raise ValueError('duplicate or out-of-order DVL '+stream+' timestamp')
        self.source_stamps[stream] = source_ns
        transmit_ns = source_ns if transmit_ns is None else transmit_ns
        if transmit_ns < source_ns:
            raise ValueError('DVL transmission precedes measurement')
        # The minimum receive-minus-transmit offset removes varying queueing
        # delay. Constant minimum transit latency remains unobservable here.
        candidate = receive_ns-transmit_ns
        self.offset_ns = candidate if self.offset_ns is None else min(self.offset_ns, candidate)
        stamp = source_ns+self.offset_ns
        previous = self.output_stamps.get(stream)
        if stamp <= 0 or (previous is not None and stamp <= previous):
            raise ValueError('non-increasing mapped DVL '+stream+' timestamp')
        self.output_stamps[stream] = stamp
        return stamp
