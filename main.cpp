#include <iostream>
#include <string>
#include <string_view>
#include <vector>
#include <ranges>
#include <chrono>
#include <fstream>
#include "opencv4/opencv2/opencv.hpp"
// TIP To <b>Run</b> code, press <shortcut actionId="Run"/> or click the <icon src="AllIcons.Actions.Execute"/> icon in the gutter.


unsigned int getSquaredDistance(const cv::Point2i p1, const cv::Point2i p2)
{
    return std::pow(p1.x - p2.x, 2) + std::pow(p1.y - p2.y, 2);
}

std::pair<cv::Point2i, cv::Point2i>  getMaximumDistancePoints(const std::vector<cv::Point2i>& points)
{
    uint32_t distance = 0;
    cv::Point2i a_point;
    cv::Point2i b_point;
    for (int a = 0; a < points.size(); a++)
    {
        //for (int b = a+1; b < points.size(); b++)
        for (int b = 0; b < points.size(); b++)
        {
            const unsigned int new_distance = getSquaredDistance(points[a], points[b]);
            if (new_distance > distance)
            {
                distance = new_distance;
                a_point = points[a];
                b_point = points[b];
            }
        }

    }

    return std::make_pair(a_point, b_point);
}

float calculateMaximumDistance(const std::vector<cv::Point2i>& points)
{
    std::pair<cv::Point2i, cv::Point2i> point_pair = getMaximumDistancePoints(points);
    const float distance = std::sqrt(getSquaredDistance(point_pair.first, point_pair.second));
    return distance;

}

int calculateThreshold(const  cv::Mat& image, const  std::vector<cv::Point2i>& pixels, int old_t, int w)
{
    int best_t = 0;
    for (int i = 0; i < pixels.size(); i++)
    {
            const int new_t = image.at<cv::uint8_t>(pixels[i]);
            best_t = std::max(best_t, new_t);
    }

    return std::max(best_t, old_t) + w ;
}

/*float calculateRoundnessFC(const int size, const int N)
{
    const float result = (4*size) / (std::numbers::pi * N*N);
    return result;
}*/

inline float calculateRoundnessFC(const int size, const float N)
{
    const float result = (4*size) / (std::numbers::pi * N*N);
    return result;
}

inline bool isInWindow(cv::Point current_point, cv::Point2i center, int N)
{

    int left_boundary = center.x - N/2;
    int right_boundary = center.x + N/2;
    int top_boundary = center.y - N/2;
    int bottom_boundary = center.y + N/2;

    bool left_test = current_point.x >= left_boundary;
    bool right_test = current_point.x < right_boundary;
    bool top_test = current_point.y >= top_boundary;
    bool bottom_test = current_point.y < bottom_boundary;

    return left_test && right_test && top_test && bottom_test;
}

inline bool isValidPosition(const cv::Mat& image, const  int x, const  int y)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return x >= 0 && y >= 0 && x < max_x && y < max_y;
}

inline bool isValidPosition(const cv::Mat& image, const cv::Point2i point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.x >= 0 && point.y >= 0 && point.x < max_x && point.y < max_y;
}

inline bool isValidPosition(const cv::Mat& image, const std::pair<int,int> point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.first >= 0 && point.second >= 0 && point.first < max_x && point.second < max_y;
}

inline bool isInVector(const cv::Point2i point, const std::vector<cv::Point2i>& pixels)
{
    return std::find(pixels.begin(), pixels.end(), point) != pixels.end();
}

inline bool isInSet(const cv::Point2i point, const std::set<std::pair<int,int> >& pixels)
{
    const std::pair<int,int> point_pair(point.x,point.y);
    return pixels.contains(point_pair);
}

inline bool isInSet(const std::pair<int,int> point, const std::set<std::pair<int,int> >& pixels)
{
    return pixels.contains(point);
    //return std::find(pixels.begin(), pixels.end(), point_pair) != pixels.end();
}

std::vector<cv::Point2i> getNeighbours(const std::vector<cv::Point2i>& pixels, const cv::Mat& image)
{
    std::vector<cv::Point2i> visitedPixels;

    for (int i = 0; i < pixels.size(); i++)
    {
        cv::Point2i currentPoint = pixels[i];

        //top left
        cv::Point2i new_pixel;
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top right
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y-1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }


        //left
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //right
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom left
        new_pixel.x = currentPoint.x-1;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.x = currentPoint.x;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.x = currentPoint.x+1;
        new_pixel.y = currentPoint.y+1;
        if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }
    }
    return visitedPixels;
}

std::vector<std::pair<int,int> > getNeighbours(const std::set<std::pair<int,int> >& pixels, const cv::Mat& image, const std::set<std::pair<int,int> >& visitedPixelsPastRuns)
{
    std::vector<std::pair<int,int> > visitedPixels;


    for (auto i = pixels.begin(); i != pixels.end(); i++)
    {
        const std::pair<int,int> currentPoint = *i;

        //top left
        std::pair<int,int> new_pixel;
        new_pixel.first = currentPoint.first-1;
        new_pixel.second = currentPoint.second-1;

        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
           //do nothing
        }

        //else if (!isInVector(new_pixel,visitedPixels) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top middle
        new_pixel.first = currentPoint.first;
        new_pixel.second = currentPoint.second-1;

        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //top right
        new_pixel.first = currentPoint.first+1;
        new_pixel.second = currentPoint.second-1;

        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }


        //left
        new_pixel.first = currentPoint.first-1;
        new_pixel.second = currentPoint.second;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //middle
        new_pixel.first = currentPoint.first;
        new_pixel.second = currentPoint.second;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //right
        new_pixel.first = currentPoint.first+1;
        new_pixel.second = currentPoint.second;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom left
        new_pixel.first = currentPoint.first-1;
        new_pixel.second = currentPoint.second+1;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.first = currentPoint.first;
        new_pixel.second = currentPoint.second+1;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }

        //bottom middle
        new_pixel.first = currentPoint.first+1;
        new_pixel.second = currentPoint.second+1;
        if (isInSet(new_pixel,visitedPixelsPastRuns))
        {
            //do nothing
        }
        else if (!(std::ranges::find(visitedPixels,new_pixel) != visitedPixels.end()) && !isInSet(new_pixel,pixels) && isValidPosition(image,new_pixel))
        {
            visitedPixels.push_back(new_pixel);
        }
    }
    return visitedPixels;
}

std::pair<std::vector<cv::Point2i>, float> step1to4(const cv::Mat& image, float w, int N, int M, cv::Point2i position) {
    std::vector<cv::Point2i> pixels;
    float threshold = image.at<uint8_t>(position);

    //for starting take the starting pixel and add it to visited pixels aka Dp
    pixels.push_back(position);

    bool window_hit = false;
    int iteration = 0;

    while (!window_hit)
    {

        //std::cout << iteration++ << std::endl;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);


        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(neighbours[i]);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;

                pixels.push_back(neighbours[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(neighbours[i],position,N))
                {
                    window_hit  = true;
                    //std::cout << "Window Hit at #pixels: " << pixels.size() << std::endl;
                }

            }
        }

        if (foundThresholdPassingNeighbours == 0)
        {
            uint8_t minimum = 255;
            int index = 0;
            for (int i = 0; i < neighbours.size(); i++)
            {
                const uint8_t color = std::min(minimum,image.at<uint8_t>(neighbours[i]));
                if (minimum > color)
                {
                    minimum = color;
                    index = i;
                }
            }
            maximum = image.at<uint8_t>(neighbours[index]);
            pixels.push_back(neighbours[index]);


        }


        threshold = std::max((float)maximum, threshold) + w;

        //pixels.insert(pixels.end(), neighbours.begin(), neighbours.end());
        neighbours.clear();
    }

    return std::make_pair(pixels,threshold);
}

std::vector<cv::Point2i> step5to8(const cv::Mat& image, std::vector<cv::Point2i>& pixels, float threshold, float w, int N, int M, cv::Point2i centerOfWindow)
{
    //for starting take the starting pixel and add it to visited pixels aka Dp

    bool window_hit = false;

    while (!window_hit)
    {
        window_hit = false;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);

        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(neighbours[i]);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;
                pixels.push_back(neighbours[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(neighbours[i],centerOfWindow,N))
                {
                    N = N+2;
                    if (N > M)
                    {
                        window_hit  = true;
                    }
                }
            }
        }

        threshold = std::max((float)maximum, threshold) + w;

        if (foundThresholdPassingNeighbours == 0)
        {
            break;
        }
        neighbours.clear();
    }

    return pixels;
}

bool isValidPosition(const cv::Mat& image, int N, int M, int x, int y)
{
    return (x-M/2 > 0 && x+M/2 < image.cols) && (y-M/2 > 0 && y+M/2 < image.rows);
}

bool isValidPosition(const cv::Mat& image, int M, int x, int y)
{
    return (x-M/2 > 0 && x+M/2 < image.cols) && (y-M/2 > 0 && y+M/2 < image.rows);
}

float percolatePixel(const cv::Mat& image, float w, int N, int M, cv::Point2i current_pixel, int skip=-1 )
{
    //std::cout << "Starting with pixel " << current_pixel.x << " " << current_pixel.y << std::endl;
    std::pair<std::vector<cv::Point2i>, float> pixels_threshold = step1to4(image, w, N, M,current_pixel);
    std::vector<cv::Point2i> pixels = pixels_threshold.first;
    float threshold = pixels_threshold.second;

    const float roundness_skip = calculateRoundnessFC(pixels.size(),N);


    if (roundness_skip > 0.8 && skip > 0)
    {
        int avg_color_sum = 0;
        uint8_t min_color = 255;
        for (int i = 0; i < pixels.size(); i++) {
            avg_color_sum += image.at<uint8_t>(pixels[i]);
            min_color = std::min(min_color,image.at<uint8_t>(pixels[i]));
        }

        float avg_color = ((float)avg_color_sum)/pixels.size();
        if (avg_color > 120 && min_color > 80)
        {
            return roundness_skip;
        }
    }




    //std::cout << "\t Step1to4 done: " << pixels.size() << std::endl;
    std::vector<cv::Point2i> percolated_pixels = step5to8(image,pixels,threshold,w,N+2,M,current_pixel);
    //std::cout << "\t Step5to8 done: " << percolated_pixels.size() << std::endl;
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),M);


    /*
    //use calculateMaximumDistance
    const std::pair<cv::Point2i, cv::Point2i > maximum_distance_points = getMaximumDistancePoints(percolated_pixels);
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),std::sqrt(getSquaredDistance(maximum_distance_points.first,maximum_distance_points.second)));
    */
    return roundness;
}




cv::Mat percolation(const cv::Mat& image, float w, int N, int M, int skip_threshold=-1)
{
    cv::Mat resultImage(image.rows, image.cols,CV_32F,1.0f); // 1.0 because 1.0 is background in percolation


    for (int y = 0; y < image.rows; y++)
    {
        std::cout << "Line: " << y << " of " << image.rows  << std::endl;
        #pragma omp parallel for
        for (int x = 0; x < image.cols; x++)
        {
            if (x % 100 == 0)
            {
                std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
            }
            if (isValidPosition(image,N,M,x,y))
            {
                resultImage.at<float>(y,x) = percolatePixel(image, w, N, M, cv::Point2i(x,y),skip_threshold);
            }
        }
    }
    return resultImage;
}

void filterPixelWithPercolation(const cv::Mat& image, const cv::Point2i& current_pixel, std::map<std::pair<int,int>, float>& crack_pixels, std::map<std::pair<int,int>, float>& background_pixels,  float fc_max, float radius_max, int N, std::set<std::pair<int,int> >& all_classified_pixels)
{
    std::vector<cv::Point2i> pixels; //all pixels we have to look at. start with the central pixel / current pixel
    pixels.push_back(current_pixel);
    const uint8_t color_limit = (uint8_t) (fc_max * 255); //set the threshold


    std::vector<std::pair<int,int> > neighbours; //the pixels next to the pixels in the pixels vector
    std::map<std::pair<int,int>, float> potential_crack_pixels; //potential_crack_pixels are the pixels which might be part of the crack. check them and write them in crack or background: potential_crack_pixels
    std::set<std::pair<int,int> > new_potential_crack_pixels; //potential_crack_pixels are the pixels which might be part of the crack. check them and write them in crack or background: potential_crack_pixels


    int old_size = 0;
    const int limit = 40;
    int counter = 0;

    std::set<std::pair<int,int> > set_of_all_added_pixels; //potential_crack_pixels are the pixels which might be part of the crack. check them and write them in crack or background: potential_crack_pixels
    set_of_all_added_pixels.insert(std::make_pair(current_pixel.x, current_pixel.y));
    new_potential_crack_pixels.insert(std::make_pair(current_pixel.x, current_pixel.y));

    potential_crack_pixels[std::make_pair(current_pixel.x,current_pixel.y)] = image.at<uint8_t>(current_pixel);
    do {
        //neighbours = getNeighbours(pixels,image);
        //neighbours = getNeighbours(pixels_testrun,image);
        neighbours = getNeighbours(new_potential_crack_pixels,image, set_of_all_added_pixels);
        new_potential_crack_pixels.clear();

        old_size = new_potential_crack_pixels.size();
        for (int i = 0; i < neighbours.size(); i++)
        {
            const std::pair<int,int> current_point = neighbours[i];
            if ( image.at<uint8_t>(current_point.second,current_point.first)  < color_limit)
            {
                //all_classified_pixels.insert(std::make_pair(neighbours[i].x, neighbours[i].y));

                //potential_crack_pixels[temp_coords] = image.at<uint8_t>(neighbours[i]);
                new_potential_crack_pixels.insert(current_point);
            }
        }

        pixels.clear();

        auto it = new_potential_crack_pixels.begin(); //
        //std::advance(it, old_size - 1);
        for(; it != new_potential_crack_pixels.end(); ++it)
        {
            //const std::pair<int,int> temp_coords = it->first;
            //set_of_all_added_pixels.insert(temp_coords);
            set_of_all_added_pixels.insert(*it);
        }

        neighbours.clear();

        counter++;

        if (counter >= limit)
        {
            //std::cout << "[" << current_pixel << "] Limit reached, sizeof found potential pixels: " << potential_crack_pixels.size() << std::endl;
            break;
        }


    }while(potential_crack_pixels.size() != old_size);

    int minx=INT_MAX, miny=INT_MAX, maxx=0, maxy=0;
    for (auto it = set_of_all_added_pixels.begin(); it != set_of_all_added_pixels.end(); ++it)
    {
            minx=std::min(it->first,minx);
            miny=std::min(it->second,minx);
            maxx=std::max(it->first,minx);
            maxy=std::max(it->second,minx);

    }

    const int radius_x = (maxx-minx)/2;
    const int radius_y = (maxy-miny)/2;
    const int radius_longest_side = std::max(radius_x,radius_y);


    float fc = calculateRoundnessFC(potential_crack_pixels.size() ,radius_longest_side);
    std::vector<cv::Point2i> result_pixels;

    for(auto it = set_of_all_added_pixels.begin(); it != set_of_all_added_pixels.end(); ++it)
    {
        const std::pair<int,int> convert_coords = *it;
        result_pixels.push_back(cv::Point2i(convert_coords.first,convert_coords.second));
    }

    float radius = calculateMaximumDistance(result_pixels);

    //Background Check. If background save all pixels as background pixels
    if (fc > fc_max || radius < radius_max)
    {
        //background_pixels.insert(potential_crack_pixels.begin(),potential_crack_pixels.end());

        for(auto it = set_of_all_added_pixels.begin(); it != set_of_all_added_pixels.end(); ++it)
        {
            const std::pair<int,int> convert_coords = *it;
            background_pixels[convert_coords] = image.at<uint8_t>(convert_coords.second,convert_coords.first);
        }
        all_classified_pixels.insert(set_of_all_added_pixels.begin(),set_of_all_added_pixels.end());
    }
    //Background Check failed. Save all pixels as crack pixels
    else
    {
        //crack_pixels.insert(potential_crack_pixels.begin(),potential_crack_pixels.end());
        for(auto it = set_of_all_added_pixels.begin(); it != set_of_all_added_pixels.end(); ++it)
        {
            const std::pair<int,int> convert_coords = *it;
            crack_pixels[convert_coords] = image.at<uint8_t>(convert_coords.second,convert_coords.first);
        }
        all_classified_pixels.insert(set_of_all_added_pixels.begin(),set_of_all_added_pixels.end());

    }

    /*
    if (counter >= limit)
    {
        std::cout << "\t Limited hit Output:" << std::endl;

        for(auto it = potential_crack_pixels.begin(); it != potential_crack_pixels.end(); ++it)
        {

            const std::pair<int,int> convert_coords = it->first;
            std::cout << "\t" << convert_coords.first << " " << convert_coords.second << std::endl;

        }
    }
    */





    //check if FC < FC_max for all the percolated pixels
    //check is radius (distance?) is smaller the radius max. take radius * 2, maybe?

    /*

    The pixel of the image which needs denoising processing is set as center pixel P, the pixel P is added to the percolation region Dp, the parameters FcMax and radiusMax are initialized.
    The eight neighboring regions of Dp are defined as the candidate region Dc. The pixels in Dc with brightness less than FcMax × 255 are percolated and added to Dp.
    When the percolation region Dp is not updated, the process goes to step 4; otherwise the process goes back to step 2.
    Calculate the radius of circumcircle of the percolation region Dp, and calculate Fc according to the formula 3 at the same time.
    If Fc>FcMax||radius < radiusMax, the percolation region Dp is the noise region, and all the pixels in Dp are determined to be background pixels; otherwise, these pixels are determined to be crack pixels.


     */
}

std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> >  percolationFilter(cv::Mat image, float fc_max, float radius_max, int M)
{

    std::map<std::pair<int,int>, float> crack_pixels;
    std::map<std::pair<int,int>, float> background_pixels;

    std::set<std::pair<int,int> > all_classified_points;

    for (int y = 0; y < image.rows; y++)
    {
        std::cout << "Line: " << y << " of " << image.rows  << std::endl;
        for (int x = 0; x < image.cols; x++)
        {
            const std::pair<int,int> current_pixel_as_pair(x,y);

            if (all_classified_points.find(current_pixel_as_pair) != all_classified_points.end())
            {
                //std::cout << x << " " << y << " is in set. Skipped. # Unique points " << all_classified_points.size() << std::endl;
                continue;
            }
            else if (crack_pixels.find( current_pixel_as_pair) != crack_pixels.end())
            {
                //std::cout << x << " " << y << " Crack Skipped " << std::endl;
                continue;
            }

            else if (background_pixels.find( current_pixel_as_pair) != background_pixels.end())
            {
                //std::cout << x << " " << y << " Background Skipped " << std::endl;
                continue;
            }
            else
            {
                /*
                if (x % 100 == 0)
                {
                    std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
                }
                */
                if (isValidPosition(image,M,x,y))
                {
                    filterPixelWithPercolation(image,cv::Point2i(x,y),crack_pixels,background_pixels,fc_max,radius_max, M,all_classified_points);
                }
            }
        }
    }

    return std::make_pair(crack_pixels,background_pixels);
}


void unittest_isInVector()
{
    std::vector<cv::Point2i> points;
    points.push_back(cv::Point2i(0,0));
    points.push_back(cv::Point2i(1,1));
    points.push_back(cv::Point2i(2,3));
    points.push_back(cv::Point2i(4,4));

    cv::Point2i testpoint = cv::Point2i(1,1) ;
    std::cout << "Should be in points " << isInVector(testpoint,points) << std::endl;

    testpoint = cv::Point2i(2,1) ;

    std::cout << "Should not be in points " << isInVector(testpoint,points) << std::endl;


}

void unittest_isinWindow()
{
    cv::Point2i testpoint = cv::Point2i(14,14) ;
    cv::Point2i center = cv::Point2i(15,15) ;
    int N = 10;
    std::cout << "isInWindow 14,14:  " << isInWindow(testpoint,center,N) << std::endl;
    testpoint = cv::Point2i(2,2) ;
    std::cout << "isInWindow 2,2:  " << isInWindow(testpoint,center,N) << std::endl;

}

void unittest_filter()
{
    std::string image_path = "../results/";
    //std::string image_name = "crack_small_128_result_image_08.png";
    std::string image_name = "crack_small_128_result_image_08.png";

    int dot_position = image_name.find_first_of(".");

    const float fc_max = 0.25f;
    const float radius_max = 20.0f;
    const int M = 41;

    std::string image_name_without_extension = image_name;

    if (dot_position != std::string::npos)
    {
        image_name_without_extension = image_name.substr(0,dot_position);
    }

    //auto x = std::views::split(image_name,".").front();


    //cv::Mat image = cv::imread("../data/crack.png");
    cv::Mat image = cv::imread(image_path+image_name);
    cv::Mat gray;

    cv::Mat crack_image = cv::Mat(image.rows,image.cols,CV_8UC1,cv::Scalar(0));
    cv::Mat background_image = cv::Mat(image.rows,image.cols,CV_8UC1,cv::Scalar(0));;

    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    auto start = std::chrono::high_resolution_clock::now();
    std::pair<std::map<std::pair<int,int>, float>,  std::map<std::pair<int,int>, float> > result_pixels = percolationFilter(gray,fc_max,radius_max,M);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Runtime: " << duration.count() << std::endl;

    std::map<std::pair<int,int>, float> crack_pixels = result_pixels.first;
    std::map<std::pair<int,int>, float> background_pixels = result_pixels.second;

    for(auto it = crack_pixels.begin(); it != crack_pixels.end(); ++it)
    {
        const std::pair<int,int> temp_coords = it->first;
        crack_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
    }

    for(auto it = background_pixels.begin(); it != background_pixels.end(); ++it)
    {
        const std::pair<int,int> temp_coords = it->first;
        background_image.at<uint8_t>(temp_coords.second,temp_coords.first) = 255;
    }

    imwrite(image_path+"background_"+image_name,background_image);
    imwrite(image_path+"crackground_"+image_name,crack_image);
}

int main()
{
    // TIP Press <shortcut actionId="RenameElement"/> when your caret is at the <b>lang</b> variable name to see how CLion can help you rename it.

    //Parameters
    int N = 21;
    int M = 41;
    float Ts_for_FC = 0.6f;
    float w = 1;
    int skip_threshold = 128;


    unittest_isInVector();
    unittest_isinWindow();
    unittest_filter();
    exit(0);


    //

    std::string image_path = "../data/";
    std::string image_name = "crack_region.png";

    int dot_position = image_name.find_first_of(".");

    std::string image_name_without_extension = image_name;

    if (dot_position != std::string::npos)
    {
        image_name_without_extension = image_name.substr(0,dot_position);
    }

    //auto x = std::views::split(image_name,".").front();


    //cv::Mat image = cv::imread("../data/crack.png");
    cv::Mat image = cv::imread(image_path+image_name);
    cv::Mat gray;

    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    //cv::resize(gray,gray,cv::Size(gray.cols/2,gray.rows/2));

    /*
    cv::imshow("image", gray);
    cv::waitKey();
    */
    auto start = std::chrono::high_resolution_clock::now();

    cv::Mat percolatedImage = percolation(gray,w,N,M,skip_threshold);
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);


    std::string skip_string = std::to_string(skip_threshold);
    std::cout << "Runtime: " << duration.count() << std::endl;
    std::ofstream outfile ("../results/runtime_"+image_name_without_extension+"_"+skip_string+".txt");
    outfile << "Runtime: " << duration.count() << std::endl;
    outfile.close();


    cv::Mat output_image;
    percolatedImage.convertTo(output_image, CV_8U, 255.0);
    imwrite("../results/"+image_name_without_extension+"_"+skip_string+"_result_image.png",output_image);
    cv::Mat binary_image;
    cv::threshold(output_image,binary_image,128,255,cv::THRESH_BINARY);
    imwrite("../results/"+image_name_without_extension+"_"+skip_string+"_binary_image.png",binary_image);



    /*
    cv::imshow("image", percolatedImage);
    cv::waitKey();
    */

    return 0;
    // TIP See CLion help at <a href="https://www.jetbrains.com/help/clion/">jetbrains.com/help/clion/</a>. Also, you can try interactive lessons for CLion by selecting 'Help | Learn IDE Features' from the main menu.
}