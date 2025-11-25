#include "percolation.h"

unsigned int getSquaredDistance(const cv::Point2i p1, const cv::Point2i p2)
{
    return std::pow(p1.x - p2.x, 2) + std::pow(p1.y - p2.y, 2);
}

void renderImage(cv::Mat& image, std::set<std::pair<int,int> >& pixels, float value)
{
    for (auto iter = pixels.begin(); iter != pixels.end(); ++iter)
    {
        image.at<float>(iter->second, iter->first) = value;
    }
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

std::vector<cv::Point2i> getNeighbours(const std::vector<cv::Point2i>& pixels, const cv::Mat& image)
{
    std::vector<cv::Point2i> visitedPixels;

    for (int i = 0; i < pixels.size(); i++)
    {
        cv::Point2i currentPoint = pixels[i];

        for (int offset_x = -1; offset_x < 2; ++offset_x)
        {
            for (int offset_y = -1; offset_y < 2; ++offset_y)
            {
                cv::Point2i new_pixel;
                new_pixel.x = currentPoint.x + offset_x;
                new_pixel.y = currentPoint.y + offset_y;
                if (!isInVector(new_pixel,visitedPixels) && !isInVector(new_pixel,pixels) && isValidPosition(image,new_pixel))
                {
                    visitedPixels.push_back(new_pixel);
                }
            }
        }
    }
    return visitedPixels;
}

std::set<std::pair<int,int> > getNeighbours(const std::set<std::pair<int,int> >& pixels, const cv::Mat& image, const std::set<std::pair<int,int> >& visitedPixelsPastRuns)
{
    std::set<std::pair<int,int> > visitedPixels;


    for (auto i = pixels.begin(); i != pixels.end(); ++i)
    {
        const std::pair<int,int> currentPoint = *i;

        for (int offset_x = -1; offset_x < 2; ++offset_x)
        {
            for (int offset_y = -1; offset_y < 2; ++offset_y)
            {
                std::pair<int,int> new_pixel;
                new_pixel.first = currentPoint.first + offset_x;
                new_pixel.second = currentPoint.second + offset_y;
                if ( !(offset_x == 0 && offset_y == 0) && !pixels.contains(new_pixel) && isValidPosition(image,new_pixel) && !visitedPixelsPastRuns.contains(new_pixel) ) //!isInSet(new_pixel,visitedPixelsPastRuns))
                {
                    visitedPixels.insert(new_pixel);
                }
            }
        }
    }

    //std::vector<std::pair<int,int>> visitedPixelsVector(visitedPixels.begin(),visitedPixels.end());

    return visitedPixels;
}


std::pair<std::set<std::pair<int, int>>, float> step1to4SpeedUpQ(const cv::Mat& image, float w, int N, int M, std::pair<int, int> position, std::set<std::pair<int,int> > backgroundPixels, std::set< std::pair<int,int> > crackPixels, const int background_constant)
{
    std::set<std::pair<int, int>> pixels;
    float threshold = image.at<uint8_t>(position.second, position.first);

    const uint8_t center_color = image.at<uint8_t>(position.second, position.first);

    pixels.insert(position);

    bool window_hit = false;
    int iteration = 0;

    while (!window_hit)
    {

        //std::cout << iteration++ << std::endl;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::set<std::pair<int, int>> visited_pixels_past_runs;
        std::set<std::pair<int, int>> neighbours  = getNeighbours(pixels, image, visited_pixels_past_runs);


        for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
        {
            const uint8_t color = image.at<uint8_t>(i->second, i->first);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;

                pixels.insert(*i);
                maximum = std::max(maximum,color);
                if (!isInWindow(*i,position,N))
                {
                    window_hit  = true;
                    //std::cout << "Window Hit at #pixels: " << pixels.size() << std::endl;
                }

            }
        }

        if (foundThresholdPassingNeighbours == 0)
        {
            uint8_t minimum = 255;
            auto it = neighbours.begin();
            for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
            {
                const uint8_t color = std::min(minimum,image.at<uint8_t>(i->second, i->first));
                if (minimum > color)
                {
                    minimum = color;
                    it = i;
                }
            }
            maximum = image.at<uint8_t>(it->second, it->first);
            pixels.insert(*it);


        }

        threshold = std::max((float)maximum, threshold) + w;

        //pixels.insert(pixels.end(), neighbours.begin(), neighbours.end());
        neighbours.clear();
    }


    return std::make_pair(pixels,threshold);
}

std::pair<std::set<std::pair<int, int>>, float> step1to4(const cv::Mat& image, float w, int N, int M, std::pair<int, int> position)
{
    std::set<std::pair<int, int>> pixels;
    float threshold = image.at<uint8_t>(position.second, position.first);

    //for starting take the starting pixel and add it to visited pixels aka Dp
    pixels.insert(position);

    bool window_hit = false;
    int iteration = 0;

    while (!window_hit)
    {

        //std::cout << iteration++ << std::endl;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::set<std::pair<int, int>> visited_pixels_past_runs;
        std::set<std::pair<int, int>> neighbours  = getNeighbours(pixels, image, visited_pixels_past_runs);


        for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
        {
            const uint8_t color = image.at<uint8_t>(i->second, i->first);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;

                pixels.insert(*i);
                maximum = std::max(maximum,color);
                if (!isInWindow(*i,position,N))
                {
                    window_hit  = true;
                    //std::cout << "Window Hit at #pixels: " << pixels.size() << std::endl;
                }

            }
        }

        if (foundThresholdPassingNeighbours == 0)
        {
            uint8_t minimum = 255;
            auto it = neighbours.begin();
            for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
            {
                const uint8_t color = std::min(minimum,image.at<uint8_t>(i->second, i->first));
                if (minimum > color)
                {
                    minimum = color;
                    it = i;
                }
            }
            maximum = image.at<uint8_t>(it->second, it->first);
            pixels.insert(*it);


        }


        threshold = std::max((float)maximum, threshold) + w;

        //pixels.insert(pixels.end(), neighbours.begin(), neighbours.end());
        neighbours.clear();
    }

    return std::make_pair(pixels,threshold);
}

std::set<std::pair<int, int>> step5to8(const cv::Mat& image, std::set<std::pair<int, int>>& pixels, float threshold, float w, int N, int M, std::pair<int, int> centerOfWindow)
{
    //for starting take the starting pixel and add it to visited pixels aka Dp

    bool window_hit = false;

    while (!window_hit)
    {
        window_hit = false;
        uint8_t maximum = 0;
        int foundThresholdPassingNeighbours = 0;
        std::set<std::pair<int, int>> visited_pixels_past_runs;
        std::set<std::pair<int, int>> neighbours  = getNeighbours(pixels, image, visited_pixels_past_runs);

        for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
        {
            const uint8_t color = image.at<uint8_t>(i->second, i->first);
            if (color < threshold)
            {
                foundThresholdPassingNeighbours++;
                pixels.insert(*i);
                maximum = std::max(maximum,color);
                if (!isInWindow(*i,centerOfWindow,N))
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

float percolatePixel(const cv::Mat& image, float w, int N, int M, std::pair<int, int> current_pixel, int skip )
{
    //std::cout << "Starting with pixel " << current_pixel.x << " " << current_pixel.y << std::endl;
    std::pair<std::set<std::pair<int, int>>, float> pixels_threshold = step1to4(image, w, N, M,current_pixel);
    std::set<std::pair<int, int>> pixels = pixels_threshold.first;
    float threshold = pixels_threshold.second;

    const float roundness_skip = calculateRoundnessFC(pixels.size(),N);


    if (roundness_skip > 0.8 && skip > 0)
    {
        int avg_color_sum = 0;
        uint8_t min_color = 255;
        for (auto i = pixels.begin(); i != pixels.end(); ++i)
        {
            avg_color_sum += image.at<uint8_t>(i->second, i->first);
            min_color = std::min(min_color,image.at<uint8_t>(i->second, i->first));
        }

        float avg_color = ((float)avg_color_sum)/pixels.size();
        if (avg_color > 120 && min_color > 80)
        {
            return roundness_skip;
        }
    }




    //std::cout << "\t Step1to4 done: " << pixels.size() << std::endl;
    std::set<std::pair<int, int>> percolated_pixels = step5to8(image,pixels,threshold,w,N+2,M,current_pixel);
    //std::cout << "\t Step5to8 done: " << percolated_pixels.size() << std::endl;
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),M);


    /*
    //use calculateMaximumDistance
    const std::pair<cv::Point2i, cv::Point2i > maximum_distance_points = getMaximumDistancePoints(percolated_pixels);
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),std::sqrt(getSquaredDistance(maximum_distance_points.first,maximum_distance_points.second)));
    */
    return roundness;
}

int calculateBackgroundConstant (const cv::Mat& image) //TODO
{
    float avg_color_sum = 0;
    const float scale_factor = 0.2;
    for (size_t y = 0; y < image.rows; y++)
    {
        for (size_t x = 0; x < image.cols; x++)
        {
            avg_color_sum += image.at<uint8_t>(y,x);
        }
    }

    avg_color_sum /= (image.rows*image.cols);

    const int result = avg_color_sum * scale_factor;
    //return result;
    return 20;
}

std::pair<std::set<std::pair<int,int> >, float> percolatePixelSpeedUpQ(const cv::Mat& image, float w, int N, int M, std::pair<int, int> current_pixel, float ts, std::set<std::pair<int,int> >& crack_pixels, std::set<std::pair<int,int> >& background_pixels, int background_constant, float t1_threshold_background)
{

    //std::pair<std::set<std::pair<int, int>>, float> pixels_threshold = step1to4SpeedUpQ(image, w, N, M,current_pixel,crack_pixels,background_pixels, background_constant);
    std::pair<std::set<std::pair<int, int>>, float> pixels_threshold = step1to4(image, w, N, M,current_pixel);
    std::set<std::pair<int, int>> pixels = pixels_threshold.first;
    float threshold = pixels_threshold.second;

    /*
    const float roundness = calculateRoundnessFC(pixels.size(),N);
    return std::make_pair(pixels,roundness);
    */


    //std::cout << "\t Step1to4 done: " << pixels.size() << std::endl;
    std::set<std::pair<int, int>> percolated_pixels = step5to8(image,pixels,threshold,w,N+2,M,current_pixel);
    //std::cout << "\t Step5to8 done: " << percolated_pixels.size() << std::endl;
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),M);
    return std::make_pair(percolated_pixels,roundness);

    /*
    if (roundness < ts)
    {
        return std::make_pair(percolated_pixels,roundness);
    }*/





    /*
    //use calculateMaximumDistance
    const std::pair<cv::Point2i, cv::Point2i > maximum_distance_points = getMaximumDistancePoints(percolated_pixels);
    const float roundness = calculateRoundnessFC(percolated_pixels.size(),std::sqrt(getSquaredDistance(maximum_distance_points.first,maximum_distance_points.second)));
    */
    ///return std::make_pair(std::set<std::pair<int,int> > {current_pixel},roundness);
}

cv::Mat percolationSpeedUpQParallel(const cv::Mat& image, float w, int N, int M, float ts_threshold_roundness, float t1_threshold_background, const int numthreads)
{
    cv::Mat resultImage(image.rows, image.cols,CV_32F,1.0f); // 1.0 because 1.0 is background in percolation
    const int background_constant = calculateBackgroundConstant(image);


    std::vector<std::set<std::pair<int,int> >> crack_pixels;
    crack_pixels.resize(numthreads);
    std::vector<std::set<std::pair<int,int> >> background_pixels;
    background_pixels.resize(numthreads);

    std::set<std::pair<int,int> > all_classified_points;

    int lineskips[numthreads];
    memset(lineskips, 0, sizeof(int));

    std::vector<cv::Mat> result_images(numthreads);
    std::vector<cv::Mat> fc_images(numthreads);

    for (int i = 0; i < numthreads; i++)
    {
        result_images[i] = cv::Mat(image.rows, image.cols, CV_32F, cv::Scalar(1));
    }

#pragma omp parallel num_threads(numthreads)
    for (int y = 0; y < image.rows; y++)
    {
        int tid = omp_get_thread_num();
        int worksize_y = image.rows / numthreads;
        int work_begin_y = worksize_y * tid;
        int work_end_y = work_begin_y + worksize_y;

        if (y < work_begin_y || y >= work_end_y) {
            if (tid == numthreads - 1 && y >= work_end_y)
            {
                //do nothing
            }
            else
            {
                continue;
            }
        }

#pragma omp critical
        //if (y == work_begin_y || y == work_end_y-1)
        if (true)
        {
            std::cout << "["<< tid << "] / " << work_begin_y  << ". Line: " << y << " of " << image.rows << ". BG: " << (background_pixels[tid].size()) << " Crack: " << crack_pixels[tid].size() <<  " Lineskip previous line: " << lineskips[tid] << std::endl;
        }

        lineskips[tid] = 0;
        for (int x = 0; x < image.cols; x++)
        {
            const std::pair<int,int> current_pixel_as_pair(x,y);

            if (!background_pixels[tid].contains(current_pixel_as_pair) && !crack_pixels[tid].contains(current_pixel_as_pair) && isValidPosition(image,M,x,y))
            {
                /*
                if (x % 100 == 0)
                {
                    std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
                }
                */
                std::pair<std::set<std::pair<int,int> >, float> found_pixels_pair = percolatePixelSpeedUpQ(image,w,N,M,std::make_pair(x,y),ts_threshold_roundness,crack_pixels[tid],background_pixels[tid],background_constant, t1_threshold_background);
                std::set<std::pair<int,int> > found_pixels = found_pixels_pair.first;
                const float roundness = found_pixels_pair.second;
                //if (found_pixels.size() == 1)
                if (true)
                {
                    //a background was added in the percolation process, so this pixel is a background pixel too
                    if (true)
                    {
                        const uint8_t color = image.at<uint8_t>(y,x);

                        //everything is background here
                        if (roundness >= t1_threshold_background)
                        {
                            resultImage.at<float>(y,x) = roundness ; // roundness;

                            background_pixels[tid].insert(current_pixel_as_pair );
                            for (auto it = found_pixels.begin(); it != found_pixels.end(); ++it)
                            {
                                const uint8_t new_color = image.at<uint8_t>(it->second,it->first);
                                if (new_color + 10 > color)
                                {
                                    background_pixels[tid].insert(*it);
                                    resultImage.at<float>(it->second,it->first) = roundness ; // roundness;
                                }
                            }

                        }
                            //multiple pixels are added to the crack pixels
                        else if (roundness < ts_threshold_roundness)
                        {
                            crack_pixels[tid].insert(*found_pixels.begin());
                            for (auto it = found_pixels.begin(); it != found_pixels.end(); ++it)
                            {
                                resultImage.at<float>(it->second,it->first) = roundness ; // roundness;
                            }
                            renderImage(result_images[tid],found_pixels,roundness);
                        }
                            //one pixel is added a crackpixel
                        else
                        {
                            resultImage.at<float>(y,x) = roundness ; // roundness;
                            result_images[tid].at<float>(y,x) = roundness; // roundness;
                        }
                        //resultImage.at<float>(y,x) = ((float)x) / image.cols ; // roundness;
                        resultImage.at<float>(y,x) = roundness ; // roundness;
                    }
                }
            }
            else
            {
                lineskips[tid]++;
            }

        }
    }

    cv::Mat combine_image = cv::Mat(image.rows,image.cols,CV_32F ,cv::Scalar(0));
    std::set<std::pair<int,int> > result_set;

    for (int y = 0; y < image.rows; y++)
    {
        for (int x = 0; x < image.cols; x++)
        {
            float min_color = 1;
            for (int i = 0; i < numthreads; i++)
            {
                min_color = std::min(min_color, result_images[i].at<float>(y,x));
            }
            combine_image.at<float>(y,x) = min_color;
        }
    }
    cv::Mat combinedOutputImage;
    combine_image.convertTo(combinedOutputImage, CV_8U, 255.0);
    cv::imshow("Before seriell", combinedOutputImage);
    cv::imwrite("../results/test_seriell/before_seriell.png", combinedOutputImage);
    cv::waitKey(0);

    std::set<std::pair<int,int>> combined_crack_pixels;
    std::set<std::pair<int,int>> combined_background_pixels;
    for (int i = 0; i < numthreads; i++)
    {
        combined_crack_pixels.insert(crack_pixels[i].begin(), crack_pixels[i].end());
        combined_background_pixels.insert(background_pixels[i].begin(), background_pixels[i].end());
    }

    int lineskips_i = 0;
    for (int y = 0; y < image.rows; y++)
    {
        std::cout << "Line: " << y << " of " << image.rows << ". BG: " << (combined_background_pixels.size()) << " Crack: " << combined_crack_pixels.size() <<  " Lineskip previous line: " << lineskips_i << std::endl;
        lineskips_i = 0;
        for (int x = 0; x < image.cols; x++)
        {
            const std::pair<int,int> current_pixel_as_pair(x,y);

            if (!combined_background_pixels.contains(current_pixel_as_pair) && !combined_crack_pixels.contains(current_pixel_as_pair))
            {
                /*
                if (x % 100 == 0)
                {
                    std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
                }
                */
                std::pair<std::set<std::pair<int,int> >, float> found_pixels_pair = percolatePixelSpeedUpQ(image,w,N,M,std::make_pair(x,y),ts_threshold_roundness,combined_crack_pixels,combined_background_pixels,background_constant, t1_threshold_background);
                std::set<std::pair<int,int> > found_pixels = found_pixels_pair.first;
                const float roundness = found_pixels_pair.second;
                //if (found_pixels.size() == 1)
                if (true)
                {
                    //a background was added in the percolation process, so this pixel is a background pixel too
                    if (roundness < 0)
                    {
                        std::cout << "You should not see me" << std::endl;
                        //resultImage.at<uint8_t>(y,x) = 255;
                        combined_background_pixels.insert(current_pixel_as_pair);
                        combine_image.at<float>(y,x) = 1;
                    }
                    else
                    {
                        const uint8_t color = image.at<uint8_t>(y,x);

                        if (roundness >= t1_threshold_background)
                        {
                            combined_background_pixels.insert(current_pixel_as_pair );
                            for (auto it = found_pixels.begin(); it != found_pixels.end(); ++it)
                            {
                                const uint8_t new_color = image.at<uint8_t>(it->second,it->first);
                                if (new_color + background_constant > color)
                                {
                                    combined_background_pixels.insert(*it);
                                }

                            }

                        }
                        else if (roundness < ts_threshold_roundness)
                        {
                            combined_crack_pixels.insert(current_pixel_as_pair);
                        }
                        else
                        {
                            combined_crack_pixels.insert(current_pixel_as_pair );
                        }
                        //resultImage.at<float>(y,x) = ((float)x) / image.cols ; // roundness;
                        combine_image.at<float>(y,x) = roundness ; // roundness;
                    }
                }
            }
            else
            {
                lineskips_i++;
            }

        }
    }
    combined_crack_pixels.insert(combined_background_pixels.begin(), combined_background_pixels.end());
    std::cout << combined_crack_pixels.size() << std::endl;
    cv::Mat combinedOutputImageAfter;
    combine_image.convertTo(combinedOutputImageAfter, CV_8U, 255.0);

    cv::imshow("After seriell", combinedOutputImageAfter);
    cv::waitKey(0);
    cv::destroyAllWindows();
    cv::imwrite("../results/test_seriell/after_seriell.png", combinedOutputImageAfter);


    return combine_image;



    //cv::Mat combinedImage = cv::Mat(image.rows,image.cols,CV_8UC1,cv::Scalar(0));
    //renderImage(combinedImage, result_set,255);


    return resultImage;

}

cv::Mat percolationSpeedUpQ(const cv::Mat& image, float w, int N, int M, float ts_threshold_roundness, float t1_threshold_background)
{
    cv::Mat resultImage(image.rows, image.cols,CV_32F,1.0f); // 1.0 because 1.0 is background in percolation
    const int background_constant = calculateBackgroundConstant(image);

    std::set<std::pair<int,int> > crack_pixels;
    std::set<std::pair<int,int> > background_pixels;

    std::set<std::pair<int,int> > all_classified_points;

    int lineskips = 0;

    for (int y = 0; y < image.rows; y++)
    {
        std::cout << "Line: " << y << " of " << image.rows << ". BG: " << (background_pixels.size()) << " Crack: " << crack_pixels.size() <<  " Lineskip previous line: " << lineskips << std::endl;
        lineskips = 0;
        for (int x = 0; x < image.cols; x++)
        {
            const std::pair<int,int> current_pixel_as_pair(x,y);

            if (!background_pixels.contains(current_pixel_as_pair) && !crack_pixels.contains(current_pixel_as_pair) && isValidPosition(image,M,x,y))
            {
                /*
                if (x % 100 == 0)
                {
                    std::cout << "\tLine: " << y << " reached " << x << " of " << image.cols  << std::endl;
                }
                */
                std::pair<std::set<std::pair<int,int> >, float> found_pixels_pair = percolatePixelSpeedUpQ(image,w,N,M,std::make_pair(x,y),ts_threshold_roundness,crack_pixels,background_pixels,background_constant, t1_threshold_background);
                std::set<std::pair<int,int> > found_pixels = found_pixels_pair.first;
                const float roundness = found_pixels_pair.second;
                //if (found_pixels.size() == 1)
                if (true) // TODO: Remove/Change
                {
                    //a background was added in the percolation process, so this pixel is a background pixel too
                    if (roundness < 0)
                    {
                        std::cout << "You should not see me" << std::endl;
                        //resultImage.at<uint8_t>(y,x) = 255;
                        background_pixels.insert(*found_pixels.begin());
                        resultImage.at<float>(y,x) = 1;
                    }
                    else
                    {
                        const uint8_t color = image.at<uint8_t>(y,x);

                        if (roundness >= t1_threshold_background)
                        {
                            background_pixels.insert(current_pixel_as_pair );
                            for (auto it = found_pixels.begin(); it != found_pixels.end(); ++it)
                            {
                                const uint8_t new_color = image.at<uint8_t>(it->second,it->first);
                                if (new_color + background_constant > color)
                                {
                                    background_pixels.insert(*it);
                                }

                            }

                        }
                        else if (roundness < ts_threshold_roundness)
                        {
                            crack_pixels.insert(*found_pixels.begin());
                        }
                        else
                        {
                            crack_pixels.insert(current_pixel_as_pair );
                        }
                        //resultImage.at<float>(y,x) = ((float)x) / image.cols ; // roundness;
                        resultImage.at<float>(y,x) = roundness ; // roundness;
                    }
                }
            }
            else
            {
                lineskips++;
            }

        }
    }

    return resultImage;

}


cv::Mat percolate(const cv::Mat& image, float w, int N, int M, int skip_threshold)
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
                resultImage.at<float>(y,x) = percolatePixel(image, w, N, M, std::make_pair(x, y),skip_threshold);
            }
        }
    }
    return resultImage;
}

void filterPixelWithPercolation(const cv::Mat& image, const cv::Point2i& current_pixel, std::map<std::pair<int,int>, float>& crack_pixels, std::map<std::pair<int,int>, float>& background_pixels,  float fc_max, float radius_max, int N, std::set<std::pair<int,int> >& all_classified_pixels)
{
    const uint8_t color_limit = (uint8_t) (fc_max * 255); //set the threshold


    std::set<std::pair<int,int> > neighbours;
    //std::vector<std::pair<int,int> > neighbours; //the pixels next to the pixels in the pixels vector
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
        for (auto i = neighbours.begin(); i != neighbours.end(); ++i)
        {
            const std::pair<int,int> current_point = *i;
            if ( image.at<uint8_t>(current_point.second,current_point.first)  < color_limit)
            {
                //all_classified_pixels.insert(std::make_pair(neighbours[i].x, neighbours[i].y));

                //potential_crack_pixels[temp_coords] = image.at<uint8_t>(neighbours[i]);
                new_potential_crack_pixels.insert(current_point);
            }
        }

        set_of_all_added_pixels.insert(new_potential_crack_pixels.begin(),new_potential_crack_pixels.end());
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


