import datetime
from glob import glob


#################################################################################
#   																			#
#   								UTILS			  							#
#   						Store utility functions 							#
#   																			#
#################################################################################


def expand_regex(list_pth: list[str], discard_unfound: bool = True) -> list[str]:
    """
    Given a list of path containing regex return the list
    Args:
        list_pth: list of string files path, or a unique regex string
        discard_unfound: If set to False, when a regex is not found let it stay in the list, else remove it
    Returns:
        extended list of paths resulting from glob
    """
    list_pth = [list_pth] if isinstance(list_pth, str) else list_pth
    if discard_unfound:
        out = [p for s in list_pth for p in glob(s)]
    else:
        out = []
        for p in list_pth:
            out += glob(p) or [p]
    return out


def get_date_time() -> str:
    """
    Get current time and date
    return the datetime as text
    """
    return datetime.datetime.now().strftime("%Y-%m-%d-%H:%M:%S")
