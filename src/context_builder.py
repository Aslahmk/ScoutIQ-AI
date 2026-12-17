def build_context(results):

    context_blocks = []

    for result in results:

        block = (
            f"[{result['source_id']}]\n"
            f"Player: {result['player']}\n"
            f"Team: {result['team']}\n"
            f"Competition: {result['competition']}\n"
            f"Source: {result['source']}\n"
            f"Evidence: {result['profile']}"
        )

        context_blocks.append(block)

    context = "\n\n".join(context_blocks)

    return context
