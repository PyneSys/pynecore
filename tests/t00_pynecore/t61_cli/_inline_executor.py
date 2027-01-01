"""
A thread pool without threads, for the background work of the terminal screens
"""
from concurrent.futures import Future


class InlineExecutor:
    """Runs a job when it is submitted, so its result is there at the next look."""

    def __init__(self, max_workers: int):
        """
        :param max_workers: Unused
        """

    @staticmethod
    def submit(job, *args) -> Future:
        """
        :param job: The function to run
        :param args: Its arguments
        :return: The finished future
        """
        future: Future = Future()
        try:
            future.set_result(job(*args))
        except Exception as e:
            future.set_exception(e)
        return future

    def shutdown(self, wait: bool, cancel_futures: bool) -> None:
        """
        :param wait: Unused
        :param cancel_futures: Unused
        """
