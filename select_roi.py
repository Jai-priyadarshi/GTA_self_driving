"""
Standalone ROI selector script.
Quick utility to select and save screen capture region.
"""

from src import select_screen_roi
import json


def main():
    """Main function for ROI selection."""
    print("=" * 60)
    print("ROI Selector - Screen Capture Region Selection")
    print("=" * 60)
    
    roi_region = select_screen_roi()
    
    if roi_region:
        print("\n" + "=" * 60)
        print("Selected ROI Region:")
        print("=" * 60)
        print(f"Top:    {roi_region['top']}")
        print(f"Left:   {roi_region['left']}")
        print(f"Width:  {roi_region['width']}")
        print(f"Height: {roi_region['height']}")
        print("=" * 60)
        
        # Generate Python code snippet
        print("\nPython code snippet:")
        print("-" * 60)
        print(f"monitor_region = {{")
        print(f"    'top': {roi_region['top']},")
        print(f"    'left': {roi_region['left']},")
        print(f"    'width': {roi_region['width']},")
        print(f"    'height': {roi_region['height']}")
        print(f"}}")
        print("-" * 60)
        
        # Option to save
        save = input("\nSave ROI to file? (y/n): ").strip().lower()
        if save == 'y':
            filename = input("Enter filename (default: roi_config.json): ").strip()
            if not filename:
                filename = "roi_config.json"
            
            # Save as JSON
            with open(filename, 'w') as f:
                json.dump(roi_region, f, indent=4)
            
            print(f"\nROI saved to {filename}")
            print(f"You can load it with: roi_region = json.load(open('{filename}'))")
    else:
        print("\nROI selection was cancelled.")


if __name__ == "__main__":
    main()

