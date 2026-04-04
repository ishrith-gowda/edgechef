"""web interface components."""


def create_app(*args: object, **kwargs: object) -> object:
    """lazy wrapper to avoid importing heavy pipeline deps at module load."""
    from edgechef.ui.app import create_app as _create_app

    return _create_app(*args, **kwargs)  # type: ignore[arg-type]


__all__ = ["create_app"]
