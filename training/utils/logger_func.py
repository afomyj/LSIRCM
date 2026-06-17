# import logging
# import torch.distributed as dist

# def create_logger(logging_dir):
#     """
#     Create a logger that writes to a log file and stdout.
#     """
#     if dist.get_rank() == 0:  # real logger
#         logging.basicConfig(
#             level=logging.INFO,
#             format='[\033[34m%(asctime)s\033[0m] %(message)s',
#             datefmt='%Y-%m-%d %H:%M:%S',
#             handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
#         )
#         logger = logging.getLogger(__name__)
#     else:  # dummy logger (does nothing)
#         logger = logging.getLogger(__name__)
#         logger.addHandler(logging.NullHandler())
#     return logger


# in utils/logger_func.py
import torch.distributed as dist
import logging

def create_logger(logging_dir):
    # The condition is now:
    # Create a real logger if (1) we are NOT in distributed mode,
    # OR (2) we ARE in distributed mode AND we are the main process (rank 0).
    if not dist.is_initialized() or dist.get_rank() == 0:
        # This is the main process, or not a distributed run. Create the real logger.
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:
        # This is a secondary process in a distributed run. Create a dummy logger.
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger