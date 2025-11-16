import heapq

class UserItemGraph:
    """
    Represents the User-Item interaction graph using adjacency lists
    stored in dictionaries (hash maps).
    """
    def __init__(self):
        # { user_id: set(item_ids) }
        # Stores which items a user has interacted with
        self.user_to_items = {}
        
        # { item_id: set(user_ids) }
        # Stores which users have interacted with an item
        self.item_to_users = {}

    def add_interaction(self, user, item):
        """
        Adds a single interaction between a user and an item.
        Time Complexity: O(1) average
        """
        self.user_to_items.setdefault(user, set()).add(item)
        self.item_to_users.setdefault(item, set()).add(user)

    def get_items_for_user(self, user):
        """
        Gets the set of items a user has interacted with.
        Time Complexity: O(1) average
        """
        return self.user_to_items.get(user, set())

    def get_users_for_item(self, item):
        """
        Gets the set of users who have interacted with an item.
        Time Complexity: O(1) average
        """
        return self.item_to_users.get(item, set())

    def get_all_items(self):
        """Returns a set of all items in the graph."""
        return set(self.item_to_users.keys())

class RecommendationEngine:
    """
    Implements the logic for generating recommendations based on
    the UserItemGraph.
    """
    def __init__(self, graph: UserItemGraph):
        self.graph = graph

    def jaccard_similarity(self, set1, set2):
        """
        Computes the Jaccard similarity between two sets.
        Time Complexity: O(min(|set1|, |set2|)) on average
        """
        if not set1 or not set2:
            return 0.0
        
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        
        if union == 0:
            return 0.0
        
        return intersection / union

    def recommend(self, user, k=3):
        """
        Recommends 'k' items for a user based on item-item similarity.
        
        This is a basic item-based collaborative filtering approach.
        1. Get all items the user has interacted with.
        2. For each of those items, find similar items.
        3. Aggregate the similarity scores for all candidate items.
        4. Return the top-k items the user has *not* interacted with.
        """
        user_items = self.graph.get_items_for_user(user)
        if not user_items:
            print(f"No data for user {user}. Cannot recommend.")
            return []

        #
        # ---
        # This is an item-based collaborative filtering (Item-Item CF)
        # We calculate scores for items based on their similarity to
        # items the user has already interacted with.
        # ---
        #

        scores = {}
        all_items = self.graph.get_all_items()

        for target_item in user_items:
            # Find users who interacted with the item 'user' likes
            target_users = self.graph.get_users_for_item(target_item)
            
            for other_item in all_items:
                # Skip if it's the same item or if the user already has it
                if other_item == target_item or other_item in user_items:
                    continue
                
                # Find users who interacted with the 'other' item
                other_users = self.graph.get_users_for_item(other_item)
                
                # Compute similarity between the two items
                sim = self.jaccard_similarity(target_users, other_users)
                
                if sim > 0:
                    # Add to the score. Items similar to multiple
                    # user_items will get higher scores.
                    scores[other_item] = scores.get(other_item, 0.0) + sim

        # Use a priority queue (heap) to find the k largest scores.
        # This is O(n log k), much faster than a full O(n log n) sort.
        if not scores:
            return []
            
        return heapq.nlargest(k, scores.items(), key=lambda x: x[1])

# --- Demonstration Script ---
if __name__ == "__main__":
    print("--- Initializing Recommendation System PoC ---")
    
    graph = UserItemGraph()
    engine = RecommendationEngine(graph)

    # --- 2. Populate with Sample Data ---
    print("\n--- Adding Interactions ---")
    graph.add_interaction("U1", "iPhone")
    graph.add_interaction("U1", "AirPods")
    graph.add_interaction("U2", "iPhone")
    graph.add_interaction("U2", "Watch")
    graph.add_interaction("U3", "Laptop")
    graph.add_interaction("U3", "Watch")
    graph.add_interaction("U4", "iPhone")
    graph.add_interaction("U4", "Watch")
    graph.add_interaction("U4", "AirPods")

    print("Data population complete.")
    print(f"Items for U1: {graph.get_items_for_user('U1')}")
    print(f"Users for 'Watch': {graph.get_users_for_item('Watch')}")

    # --- 3. Test Similarity ---
    print("\n--- Testing Similarity ---")
    users_iphone = graph.get_users_for_item("iPhone")
    users_watch = graph.get_users_for_item("Watch")
    sim_iphone_watch = engine.jaccard_similarity(users_iphone, users_watch)
    print(f"Users(iPhone): {users_iphone}")
    print(f"Users(Watch): {users_watch}")
    print(f"Jaccard(iPhone, Watch): {sim_iphone_watch:.4f}") # (U2, U4) / (U1, U2, U3, U4) = 2 / 4 = 0.5

    # --- 4. Test Recommendation ---
    print("\n--- Generating Recommendations ---")
    
    user_to_recommend = "U1"
    k_recommendations = 2
    
    print(f"\nGenerating {k_recommendations} recommendations for {user_to_recommend}...")
    print(f"(User {user_to_recommend} has: {graph.get_items_for_user(user_to_recommend)})")
    
    recommendations = engine.recommend(user_to_recommend, k=k_recommendations)
    
    if recommendations:
        for i, (item, score) in enumerate(recommendations):
            print(f"  {i+1}. {item} (Similarity Score: {score:.4f})")
    else:
        print("No recommendations found.")
