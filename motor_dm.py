from motor_interface import MotorDriver, MotorState


class DMMotorDriver(MotorDriver):
    """
    Adapter over DM_CAN to satisfy MotorDriver interface.
    """

    def __init__(self, serial_port: str, slave_id: int, master_id: int, logger=None,
                 baud: int = 921600, timeout: float = 0.5, auto_set_zero: bool = True):
        from DM_CAN import DM_Motor_Type, Motor, MotorControl, Control_Type
        import serial

        self.ser = serial.Serial(serial_port, baud, timeout=timeout)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()

        self.motor = Motor(DM_Motor_Type.DMH3510, slave_id, master_id)
        self.ctrl = MotorControl(self.ser)
        self.ctrl.addMotor(self.motor)

        if not self.ctrl.switchControlMode(self.motor, Control_Type.MIT):
            raise RuntimeError(f"Failed to switch to MIT mode (SlaveID={hex(slave_id)})")

        self.ctrl.enable(self.motor)
        if auto_set_zero:
            self.ctrl.set_zero_position(self.motor)

    def enable(self):
        self.ctrl.enable(self.motor)

    def disable(self):
        self.ctrl.disable(self.motor)

    def set_zero(self):
        self.ctrl.set_zero_position(self.motor)

    def command(self, torque: float, position: float = 0.0, velocity: float = 0.0,
                kp: float = 0.0, kd: float = 0.0):
        self.ctrl.controlMIT(self.motor, position, velocity, kp, kd, torque)

    def get_state(self) -> MotorState:
        return MotorState(
            position=float(self.motor.getPosition()),
            velocity=float(self.motor.getVelocity()),
            torque=float(self.motor.getTorque()),
            last_update_time=self.motor.get_last_update_time(),
        )

    def shutdown(self):
        self.ctrl.disable(self.motor)
        self.ser.close()
