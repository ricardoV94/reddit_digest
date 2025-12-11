import os
import re
from textwrap import dedent

import google.generativeai as genai
import praw
from dotenv import load_dotenv


def load_criteria(subreddit_name):
    """
    Loads the importance criteria for a given subreddit from criteria.md.
    """
    try:
        with open("criteria.md", "r", encoding="utf-8") as f:
            content = f.read()

        # Use a more robust regex to find criteria for the specific subreddit
        match = re.search(
            r"^##\s*" + re.escape(subreddit_name) + r"\s*\n(.*?)(?=\n^##\s*|\Z)",
            content,
            re.DOTALL | re.MULTILINE | re.IGNORECASE,
        )

        if match:
            return match.group(1).strip()
        return None
    except FileNotFoundError:
        print("Error: criteria.md file not found.")
        return None


def get_reddit_posts(reddit, subreddit_name, limit=10):
    """
    Fetches hot posts from a given subreddit.
    """
    subreddit = reddit.subreddit(subreddit_name)
    hot_posts = list(subreddit.hot(limit=limit))
    return hot_posts


def rank_posts_with_llm(model, posts, criteria):
    """
    Asks llm to rank posts based on criteria and returns them in ranked order.
    """
    if not posts:
        return []

    posts_text = []
    for i, post in enumerate(posts):
        posts_text.append(
            f"Post {i + 1}:\n- Title: {post.title}\n- Score: {post.score}\n- Comments: {post.num_comments}\n"
        )

    prompt = dedent(
        f"""You are an expert financial analyst for the Hungarian subreddit /r/kiszamolo.

        ## Task
        Your task is to rank each post based on a prioritized list of topics.
        - The 1st topic has a score of -0.0.
        - The 2nd topic has a score of -1.0.
        - The 3rd topic has a score of -2.0, and so on.

        ## Criteria
        {criteria}

        ## Strategy
        1. Read each post in the list below.
        2. Identify which topic from the Criteria best matches the post.
        3. If a post does not match ANY topic, assign a score of -inf.

        ## Posts
        {"".join(posts_text)}

        ## Output
        Please respond with ONLY the rank of each post, in a comma-separated list.
        For example [-1, -0, -5, -inf] if you have 4 posts.
        """
    )

    response = model.generate_content(prompt)

    try:
        # Extract ranks, e.g., "[-1, -0, -5, -inf]" -> ["-1", "-0", "-5", "-inf"]
        rank_strings = response.text.strip("[] ").split(",")

        if len(rank_strings) != len(posts):
            print(
                f"LLM response {response.text} has {len(rank_strings)} ranks for {len(posts)} posts. Mismatch."
            )
            return []

        ranked_posts_data = []
        for i, rank_str in enumerate(rank_strings):
            numeric_rank = 0.0  # Default for -0
            if rank_str.strip() == "-inf":
                numeric_rank = float("-inf")  # Lowest rank
            elif rank_str.strip().startswith("-"):
                try:
                    numeric_rank = float(rank_str.strip())
                except ValueError:
                    print(
                        f"Could not parse rank '{rank_str.strip()}'. Skipping post {i + 1}."
                    )
                    continue  # Skip this post if rank is unparseable
            else:  # Handle unexpected format, perhaps a positive number or unformatted zero
                print(
                    f"Unexpected rank format '{rank_str.strip()}'. Skipping post {i + 1}."
                )
                continue

            ranked_posts_data.append((numeric_rank, posts[i]))

        # Sort by numeric rank (less negative is better, so ascending)
        ranked_posts_data.sort(key=lambda x: x[0], reverse=True)

        return ranked_posts_data

    except Exception as e:
        print(
            f"Error parsing LLM's ranking response: {e}. Response was: '{response.text}'"
        )
        return []


def get_top_comments(post, limit=5):
    """
    Fetches the top comments from a given Reddit post.
    """
    # PRAW lazy-loads comments. Set sort order before accessing them.
    post.comment_sort = "top"
    comments = []
    # Refresh comments to apply sort and get top-level comments
    post.comments.replace_more(limit=0)
    for top_level_comment in post.comments:
        # Ignore "MoreComments" objects and stickied comments
        if (
            isinstance(top_level_comment, praw.models.MoreComments)
            or top_level_comment.stickied
        ):
            continue
        comments.append(top_level_comment.body)
        if len(comments) >= limit:
            break
    return comments


def get_llm_summaries_batch(model, posts_with_comments):
    """
    Uses LLM to translate and create consolidated summaries of multiple posts and their comments in a single batch.
    """
    if not posts_with_comments:
        return []

    # A unique separator to distinguish posts in the LLM prompt and response.
    post_separator = "---POST_SEPARATOR---"

    prompt_parts = []
    for post, comments in posts_with_comments:
        comments_text = ""
        if comments:
            comments_text = "\n\nTop Comments:\n" + "\n---\n".join(comments)

        post_content = dedent(
            f"""
            Post Title: {post.title}
            Post Body: {post.selftext}
            {comments_text}
            """
        )
        prompt_parts.append(post_content.strip())

    combined_posts_content = f"\n{post_separator}\n".join(prompt_parts)

    prompt = dedent(
        f"""Your task is to translate a batch of Hungarian Reddit posts into English.
        Each post is separated by a unique delimiter: `{post_separator}`.
        Translate each post and follow it by the same `{post_separator}` delimiter.

        ## Input format
        [Post 1 content]
        {post_separator}
        [Post 2 content]

        ## Output format
        [Translated Post 1 content]
        {post_separator}
        [Translated Post 2 content]

        Do NOT add any extra text.
        The number of separators MUST match the number of posts.

        ## Posts to translate
        {combined_posts_content}
        """
    )
    response = model.generate_content(prompt)
    # Split the response by the separator and remove any leading/trailing whitespace from each summary.
    summaries = [s.strip() for s in response.text.split(post_separator) if s.strip()]

    if len(summaries) != len(posts_with_comments):
        print(
            f"Warning: LLM returned {len(summaries)} summaries for {len(posts_with_comments)} posts. The output may be incomplete."
        )

    return summaries


def main():
    """
    Main function to orchestrate the script.
    """
    # Configuration Variables
    NUM_POSTS_TO_FETCH = 20
    NUM_POSTS_TO_SUMMARIZE = 5

    # Load environment variables
    load_dotenv()

    # Set up API clients
    genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
    reddit = praw.Reddit(
        client_id=os.getenv("REDDIT_CLIENT_ID"),
        client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
        user_agent=os.getenv("REDDIT_USER_AGENT"),
    )

    # Define subreddit and model
    SUBREDDIT = "kiszamolo"
    GEMINI_MODEL = "gemini-2.5-flash"
    model = genai.GenerativeModel(GEMINI_MODEL)

    # Load criteria
    print(f"Loading criteria for r/{SUBREDDIT}...")
    criteria = load_criteria(SUBREDDIT)
    if not criteria:
        print("Could not load criteria. Exiting.")
        return

    try:
        # Fetch posts
        print(f"\nFetching {NUM_POSTS_TO_FETCH} posts from Reddit...")
        posts = get_reddit_posts(reddit, SUBREDDIT, limit=NUM_POSTS_TO_FETCH)
        if not posts:
            print("No posts found. Exiting.")
            return

        print(f"\nAsking LLM to rank {len(posts)} posts...")
        ranked_posts = rank_posts_with_llm(model, posts, criteria)
        if not ranked_posts:
            print("LLM could not rank posts. Exiting.")
            return

        for i, (rank, post) in enumerate(ranked_posts, start=1):
            print(f"Top {i}: '{post.title}' (Raw Rank: {rank})")
            if i == NUM_POSTS_TO_SUMMARIZE:
                print("--" * 20)

        # Select the top N posts to summarize
        top_n_posts_data = ranked_posts[:NUM_POSTS_TO_SUMMARIZE]

        # Collect posts and comments for batch processing
        posts_and_comments_to_summarize = []
        print("\nFetching comments for top posts...")
        for rank, post in top_n_posts_data:
            top_comments = get_top_comments(post, limit=5)
            posts_and_comments_to_summarize.append((post, top_comments))

        print(
            f"\nAsking LLM to summarize {len(posts_and_comments_to_summarize)} posts in a batch..."
        )
        summaries = get_llm_summaries_batch(model, posts_and_comments_to_summarize)
        assert len(summaries) == len(top_n_posts_data), "Mismatch in summaries count."

        for i, ((rank, post), summary) in enumerate(zip(top_n_posts_data, summaries)):
            rank_display = "inf" if rank == float("-inf") else f"{-rank:.1f}"
            print(f"\n\n## {post.title} (rank: {rank_display})")
            print(summary)
            print(f"Link: {post.url}")
            if i < len(top_n_posts_data) - 1:
                print("\n" + "=" * 80)

    except Exception as e:
        print(f"\nAn error occurred during Reddit or LLM API calls: {e}")
        return


if __name__ == "__main__":
    main()
