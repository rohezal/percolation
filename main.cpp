#include <iostream>
#include "opencv4/opencv2/opencv.hpp"
// TIP To <b>Run</b> code, press <shortcut actionId="Run"/> or click the <icon src="AllIcons.Actions.Execute"/> icon in the gutter.


unsigned int getSquaredDistance(cv::Point2i p1, cv::Point2i p2)
{
    return std::abs(p1.x - p2.x) * std::abs(p1.y - p2.y);
}

std::pair<cv::Point2i, cv::Point2i>  getMaximumDistancePoints(std::vector<cv::Point2i> points)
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

float calculateMaximumDistance(std::vector<cv::Point2i> points)
{
    std::pair<cv::Point2i, cv::Point2i> point_pair = getMaximumDistancePoints(points);
    const float distance = std::sqrt(std::abs(point_pair.first.x - point_pair.second.x) * std::abs(point_pair.first.y - point_pair.second.y));
    return distance;

}

int calculateThreshold(cv::Mat& image, std::vector<cv::Point2i> pixels, int old_t, int w)
{
    int best_t = 0;
    for (int i = 0; i < pixels.size(); i++)
    {
            const int new_t = image.at<cv::uint8_t>(pixels[i]);
            best_t = std::max(best_t, new_t);
    }

    return std::max(best_t, old_t) + w ;
}

float calculateRoundnessFC(std::vector<cv::Point2i> pixels, int maximum)
{
    const float distance = calculateMaximumDistance(pixels);

    const float result = (4*pixels.size()) / (std::numbers::pi * distance*distance);

    return result;
}

bool isInWindow(cv::Point current_point, cv::Point2i center, int N)
{
        return !(current_point.x < (center.x - N/2) && current_point.x > (center.x + N/2) &&
        current_point.y < (center.y - N/2) && current_point.y > (center.y + N/2));
}

bool isValidPosition(const cv::Mat& image, const  int x, const  int y)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return x >= 0 && y >= 0 && x < max_x && y < max_y;
}

bool isValidPosition(const cv::Mat& image, const cv::Point2i point)
{
    const int max_y = image.rows;
    const int max_x = image.cols;

    return point.x >= 0 && point.y >= 0 && point.x < max_x && point.y < max_y;
}

bool isInVector(const cv::Point2i point, const std::vector<cv::Point2i>& pixels)
{
    for (int i = 0; i < pixels.size(); i++) {
        if (point == pixels[i]) {
            return true;
        }
    }
    return false;
}

std::vector<cv::Point2i> getNeighbours(std::vector<cv::Point2i>& pixels, cv::Mat& image)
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

std::pair<std::vector<cv::Point2i>, float> step1to4(cv::Mat& image, float w, int N, int M, cv::Point2i position) {
    std::vector<cv::Point2i> pixels;
    float threshold = image.at<uint8_t>(position);

    //for starting take the starting pixel and add it to visited pixels aka Dp
    pixels.push_back(position);

    std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);
    bool window_hit = false;

    while (!window_hit)
    {
        window_hit = false;
        uint8_t maximum = 0;
        int foundNeighbours = 0;


        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(pixels[i]);
            if (color < threshold)
            {
                foundNeighbours++;

                pixels.push_back(pixels[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(pixels[i],position,N))
                {
                    window_hit  = true;
                }

            }
        }

        if (foundNeighbours == 0)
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
            pixels.push_back(pixels[index]);


        }


        threshold = std::max((float)maximum, threshold) + w;

        //pixels.insert(pixels.end(), neighbours.begin(), neighbours.end());
        neighbours.clear();
    }

    return std::make_pair(pixels,threshold);
}

std::pair< std::vector<cv::Point2i>, float> step5to8(cv::Mat& image, std::vector<cv::Point2i>& pixels, float threshold, float w, int N, int M, cv::Point2i centerOfWindow)
{
    //float roundness = calculateRoundnessFC(pixels, threshold);
    float roundness = 0;

    //for starting take the starting pixel and add it to visited pixels aka Dp
    std::vector<cv::Point2i> neighbours  = getNeighbours(pixels, image);
    bool window_hit = false;

    while (!window_hit)
    {
        window_hit = false;
        uint8_t maximum = 0;
        int foundNeighbours = 0;

        for (int i = 0; i < neighbours.size(); i++)
        {
            const uint8_t color = image.at<uint8_t>(pixels[i]);
            if (color < threshold)
            {
                foundNeighbours++;
                pixels.push_back(pixels[i]);
                maximum = std::max(maximum,color);
                if (!isInWindow(pixels[i],centerOfWindow,N))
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

        if (foundNeighbours == 0)
        {
            break;
        }
        neighbours.clear();
    }

    return std::make_pair(pixels, roundness);
}

bool isValidPosition(cv::Mat& image, int N, int M, int x, int y)
{
    return (x-M/2 > 0 && x+M/2 < image.cols) && (y-M/2 > 0 && y+M/2 < image.rows);
}

std::pair<std::vector<cv::Point2i>,float> percolation(cv::Mat& image, float w, int N, int M)
{

    for (int y = 0; y < image.rows; y++)
    {
        for (int x = 0; x < image.cols; x++)
        {
            if (isValidPosition(image,N,M,x,y))
            {
                std::pair<std::vector<cv::Point2i>, float> pixels_threshold = step1to4(image, w, N, M,cv::Point2i(x,y));
                std::vector<cv::Point2i> pixels = pixels_threshold.first;
                float threshold = pixels_threshold.second;
            }
        }
    }
    return step5to8(image,pixels,threshold,w,N+2,M);
}




int main()
{
    // TIP Press <shortcut actionId="RenameElement"/> when your caret is at the <b>lang</b> variable name to see how CLion can help you rename it.

    //Parameters
    int N = 21;
    int M = 41;
    float Ts_for_FC = 0.6f;
    float w = 1;

    //

    cv::Mat image = cv::imread("../data/crack.png");
    cv::Mat gray;

    cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    //cv::resize(gray,gray,cv::Size(gray.cols/2,gray.rows/2));

    cv::imshow("image", gray);
    cv::waitKey();

    return 0;
    // TIP See CLion help at <a href="https://www.jetbrains.com/help/clion/">jetbrains.com/help/clion/</a>. Also, you can try interactive lessons for CLion by selecting 'Help | Learn IDE Features' from the main menu.
}